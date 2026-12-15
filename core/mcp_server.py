"""Serveur MaintiDoc_SAN, diagnostic local ou service Compose sur socket Unix."""

import argparse
import logging
import os
from pathlib import Path
import sys

from mcp.server import MCPServer
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings

from core.mcp_maintenance import SPECS as MAINTENANCE_SPECS, register_maintenance, validate_maintenance_call
from core.mcp_agent import NAME as AGENT_TOOL, register_agent_tool, validate_agent_call
from core.mcp_prompts import register_prompts, validate_prompt_call
from core.mcp_resources import register_resources, validate_resource_call
from core.mcp_tools import SPECS, DocumentTools, Scope, register_tools, validate_call
from core.security.mcp_http import (
    SQLiteTokenVerifier, audit_http_authentication, authorize_operations, document_principal,
)


SERVER_NAME = "MaintiDoc_SAN"
SERVER_VERSION = "0.7.0"
SERVER_DESCRIPTION = "Recherche documentaire MCP locale pour la maintenance SAN."
DEFAULT_HTTP_PORT = 8765
HTTP_BODY_LIMIT = 32 * 1024
HTTP_SESSIONS = 8


def create_server(root: Path | None = None, scope: Scope | None = None, *,
                  agentic: bool = False, search_timeout: int = 100,
                  generation_timeout: int = 120, qdrant_port: int | None = None,
                  catalog_url: str | None = None, http_authority: str | None = None, maintenance: bool = False) -> MCPServer:
    middleware = [validate_call, validate_resource_call, validate_prompt_call]
    if agentic:
        middleware.append(validate_agent_call)
    auth = {}
    query_tools = set(SPECS)
    if agentic:
        query_tools.add(AGENT_TOOL)
    business_tools = set(MAINTENANCE_SPECS) if maintenance else set()
    if maintenance:
        middleware.append(validate_maintenance_call)
    middleware.insert(0, authorize_operations(query_tools | business_tools, stdio=http_authority is None,
                                               maintenance_tools=business_tools))
    if http_authority is not None:
        # Activer la vérification Bearer du SDK sans publier de métadonnées OAuth.
        auth = dict(auth=AuthSettings(issuer_url=f"http://{http_authority}", resource_server_url=None),
                    token_verifier=SQLiteTokenVerifier())
    server = MCPServer(SERVER_NAME, version=SERVER_VERSION, description=SERVER_DESCRIPTION,
                       middleware=middleware, **auth)
    tools = DocumentTools(root, scope, qdrant_port=qdrant_port, catalog_url=catalog_url,
                          principal=document_principal)
    register_tools(server, tools)
    if maintenance:
        register_maintenance(server)
    register_resources(server, tools)
    register_prompts(server)
    if agentic:
        register_agent_tool(server, tools, search_timeout, generation_timeout)
    return server


def run_compose(search_timeout, generation_timeout):
    import socket

    import uvicorn
    from core.storage.config import data_root, qdrant_server_url

    path = Path(os.environ["MAINTIDOC_MCP_SOCKET"])
    url = qdrant_server_url()
    if not path.is_absolute() or url is None:
        raise ValueError("Le service Compose exige un socket absolu et un serveur Qdrant.")
    os.environ["MAINTIDOC_OLLAMA_TIMEOUT"] = str(generation_timeout)
    server = create_server(data_root(), agentic=True, catalog_url=url,
                           search_timeout=search_timeout, generation_timeout=generation_timeout,
                           http_authority="maintidoc-mcp", maintenance=True)
    app = server.streamable_http_app(
        json_response=True, max_request_body_size=HTTP_BODY_LIMIT, max_sessions=HTTP_SESSIONS,
        session_idle_timeout=600, transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True, allowed_hosts=["maintidoc-mcp"], allowed_origins=[],
        ),
    )
    # Un seul conteneur MCP possède le volume et le socket. Uvicorn reçoit le
    # descripteur déjà ouvert pour conserver les droits du socket.
    if path.is_socket():
        path.unlink()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        path.chmod(0o660)
        try:
            uvicorn.Server(uvicorn.Config(audit_http_authentication(app), proxy_headers=False, ws="none", access_log=False,
                                          timeout_graceful_shutdown=10)).run(sockets=[listener])
        finally:
            path.unlink(missing_ok=True)


def main(argv=()) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    parser = argparse.ArgumentParser(description=SERVER_DESCRIPTION)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--http-port", type=int, default=DEFAULT_HTTP_PORT)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--document")
    parser.add_argument("--generation")
    parser.add_argument("--qdrant-port", type=int)
    parser.add_argument("--maintenance", action="store_true")
    parser.add_argument("--agentic", action="store_true")
    parser.add_argument("--search-timeout", type=int, default=100)
    parser.add_argument("--generation-timeout", type=int, default=120)
    options = parser.parse_args(argv)
    scope_options = (options.snapshot, options.document, options.generation)
    if options.compose and (options.transport != "stdio" or any(scope_options)
                            or options.agentic or options.qdrant_port is not None):
        parser.error("--compose configure le transport et le catalogue via l’environnement.")
    if (any(scope_options) or options.agentic or options.qdrant_port is not None) and not all(scope_options):
        parser.error("--snapshot, --document et --generation sont requis ensemble")
    if not 5 <= options.search_timeout <= 180 or not 5 <= options.generation_timeout <= 180:
        parser.error("Les délais doivent être compris entre 5 et 180 secondes.")
    if not 1024 <= options.http_port <= 65535:
        parser.error("Le port HTTP de diagnostic doit être compris entre 1024 et 65535.")
    try:
        # Définir le mode hors ligne avant les imports différés des encodeurs.
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_DATASETS_OFFLINE="1", MAINTIDOC_RERANK_DOWNLOAD="0")
        if options.compose:
            run_compose(options.search_timeout, options.generation_timeout)
            return 0
        scope = (Scope(document_id=options.document, generation_id=options.generation)
                 if options.snapshot is not None else None)
        if options.agentic:
            # Le client Ollama existant lit ce délai pour chaque appel HTTP.
            os.environ.update(MAINTIDOC_OLLAMA_TIMEOUT=str(options.generation_timeout),
                              OLLAMA_HOST="http://127.0.0.1:11434")
        http_authority = (f"127.0.0.1:{options.http_port}"
                          if options.transport == "streamable-http" else None)
        server = create_server(options.snapshot, scope, agentic=options.agentic,
                               search_timeout=options.search_timeout,
                               generation_timeout=options.generation_timeout,
                               qdrant_port=options.qdrant_port, http_authority=http_authority, maintenance=options.maintenance)
        if options.transport == "stdio":
            # La fermeture de stdin met fin à la session et débloque run().
            server.run(transport="stdio")
        else:
            # Aucune entrée ne permet de choisir une interface réseau ou une origine distante.
            import uvicorn

            security = TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=[http_authority], allowed_origins=[f"http://{http_authority}"],
            )
            app = server.streamable_http_app(
                json_response=True, max_request_body_size=HTTP_BODY_LIMIT, max_sessions=HTTP_SESSIONS,
                session_idle_timeout=600, transport_security=security,
            )
            uvicorn.run(audit_http_authentication(app), host="127.0.0.1", port=options.http_port, proxy_headers=False,
                        ws="none", access_log=False)
    except KeyboardInterrupt:
        return 130
    except Exception:
        logging.exception("Échec du serveur MCP %s", "Compose" if options.compose else options.transport.upper())
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
