"""Client natif du SDK MCP 2.3 pour MaintiDoc_SAN."""

import argparse
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import sys

import anyio
import httpx2
from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Utiliser l'interpréteur courant sur Windows, Linux et macOS.
LAB1_PYTHON = Path(sys.executable)


def create_client(*, snapshot: Path | None = None, document: str = "",
                  generation: str = "", agentic: bool = False,
                  search_timeout: int = 100, generation_timeout: int = 120,
                  qdrant_port: int | None = None) -> Client:
    args = ["-B", "-m", "core.mcp_server"]
    if snapshot is not None:
        args += ["--snapshot", str(snapshot.resolve()), "--document", document, "--generation", generation]
    if agentic:
        args += ["--agentic", "--search-timeout", str(search_timeout),
                 "--generation-timeout", str(generation_timeout)]
    if qdrant_port is not None:
        args += ["--qdrant-port", str(qdrant_port)]
    # Transmettre uniquement les réglages nécessaires au serveur local.
    env = {key: os.environ[key] for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                                           "SENTENCE_TRANSFORMERS_HOME", "TESSDATA_PREFIX",
                                           "OLLAMA_HOST", "MAINTIDOC_OLLAMA_MODEL",
                                           "MAINTIDOC_OLLAMA_TIMEOUT", "MAINTIDOC_OLLAMA_VLM")
           if key in os.environ}
    for key in ("MAINTIDOC_USERS_DB", "MAINTIDOC_GOVERNANCE_DB", "MAINTIDOC_AUDIT_PATH"):
        if os.getenv(key):
            env[key] = str(Path(os.environ[key]).resolve())
    if os.getenv("MAINTIDOC_MCP_TOKEN_FILE"):
        env["MAINTIDOC_MCP_STDIO_TOKEN"] = _read_token()
    parameters = StdioServerParameters(
        command=str(LAB1_PYTHON),
        args=args,
        cwd=PROJECT_ROOT,
        env=env,
    )
    # Le SDK ouvre les pipes, négocie le protocole puis arrête le sous-processus.
    return Client(parameters, mode="legacy")


@asynccontextmanager
async def create_http_client(port: int):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Utilisez un port HTTP de diagnostic entre 1024 et 65535.")
    # L'appelant choisit un port local. Le proxy de l'environnement reste hors du trajet.
    url = f"http://127.0.0.1:{port}/mcp"
    async with _http_session(url) as client:
        yield client


def compose_enabled() -> bool:
    return bool(os.getenv("MAINTIDOC_MCP_SOCKET"))


def create_compose_client():
    path = Path(os.environ["MAINTIDOC_MCP_SOCKET"])
    if not path.is_absolute():
        raise ValueError("Le chemin du socket MCP doit être absolu.")
    return _http_session("http://maintidoc-mcp/mcp", uds=str(path))


def _read_token():
    """Lire le jeton de service depuis le fichier configuré sur le serveur."""
    token_file = os.getenv("MAINTIDOC_MCP_TOKEN_FILE")
    if not token_file:
        raise ValueError("Configurez MAINTIDOC_MCP_TOKEN_FILE avec le fichier privé du jeton.")
    with Path(token_file).open(encoding="ascii") as source:
        token = source.read(130).strip()
    if not 32 <= len(token) <= 128 or not token.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Le fichier de jeton MCP est invalide.")
    return token


@asynccontextmanager
async def _http_session(url, *, uds=None, token=None):
    """Envoyer le jeton de service uniquement dans l’en-tête HTTP."""
    token = _read_token() if token is None else token
    transport = httpx2.AsyncHTTPTransport(uds=uds, trust_env=False)
    async with httpx2.AsyncClient(transport=transport, timeout=httpx2.Timeout(600, connect=3),
                                  trust_env=False, follow_redirects=False,
                                  headers={"Authorization": f"Bearer {token}"}) as session:
        transport = streamable_http_client(url, http_client=session, terminate_on_close=True)
        async with Client(transport, mode="legacy") as client:
            yield client


def _session(http_port, **stdio_options):
    if http_port is not None:
        return create_http_client(http_port)
    if compose_enabled():
        return create_compose_client()
    return create_client(**stdio_options)


async def collect_pages(list_page, field: str) -> list:
    items, seen, cursor = [], set(), None
    for _ in range(100):
        page = await list_page(cursor=cursor)
        items.extend(getattr(page, field))
        cursor = page.next_cursor
        if cursor is None:
            return items
        if cursor in seen:
            break
        seen.add(cursor)
    raise ValueError("Pagination MCP invalide ou limite atteinte.")


async def inspect_server(timeout: float = 15, *, http_port: int | None = None) -> dict:
    # Le délai couvre l'initialisation et les lectures. Le SDK protège le nettoyage.
    with anyio.fail_after(timeout):
        async with _session(http_port) as client:
            server = client.server_info
            return {
                "server": server.model_dump(exclude_none=True) if server else None,
                "protocol_version": client.protocol_version,
                "capabilities": client.server_capabilities.model_dump(
                    by_alias=True, exclude_none=True
                ),
                "tools": (await client.list_tools()).tools,
                "resources": await collect_pages(client.list_resources, "resources"),
                "resource_templates": await collect_pages(client.list_resource_templates, "resource_templates"),
                "prompts": await collect_pages(client.list_prompts, "prompts"),
            }


async def call_tool(name: str, request: dict, *, snapshot: Path | None = None, document: str = "",
                    generation: str = "", timeout: float | None = None, agentic: bool = False,
                    search_timeout: int = 100, generation_timeout: int = 120,
                    qdrant_port: int | None = None, http_port: int | None = None) -> dict:
    if timeout is None:
        timeout = (570 if (http_port is not None or compose_enabled()) and name == "run_agentic_rag"
                   else search_timeout + 2 * generation_timeout + 30 if agentic else 195)
    with anyio.fail_after(timeout):
        async with _session(http_port, snapshot=snapshot, document=document, generation=generation,
                            agentic=agentic, qdrant_port=qdrant_port, search_timeout=search_timeout,
                            generation_timeout=generation_timeout) as client:
            result = await client.call_tool(name, {"request": request})
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)


async def read_resource(uri: str, *, snapshot: Path | None = None, document: str = "",
                        generation: str = "", timeout: float = 30,
                        http_port: int | None = None) -> dict:
    with anyio.fail_after(timeout):
        async with _session(http_port, snapshot=snapshot, document=document, generation=generation) as client:
            result = await client.read_resource(uri)
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)


async def get_prompt(name: str, arguments: dict[str, str], timeout: float = 15,
                     *, http_port: int | None = None) -> dict:
    # Un modèle d'instructions se récupère sans ouvrir de périmètre documentaire.
    with anyio.fail_after(timeout):
        async with _session(http_port) as client:
            result = await client.get_prompt(name, arguments)
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    parser = argparse.ArgumentParser(description="Client MCP STDIO ou HTTP de diagnostic.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--tool")
    action.add_argument("--uri", help="URI d'une ressource à lire.")
    action.add_argument("--prompt", help="Nom du modèle d'instructions.")
    parser.add_argument("--request", type=Path, help="Fichier JSON UTF-8 de la requête.")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--document")
    parser.add_argument("--generation")
    parser.add_argument("--http-port", type=int, help="Connexion Streamable HTTP à 127.0.0.1 sur /mcp.")
    parser.add_argument("--qdrant-port", type=int, help="Port du serveur Qdrant de diagnostic sur la boucle locale.")
    parser.add_argument("--agentic", action="store_true")
    parser.add_argument("--search-timeout", type=int, default=100)
    parser.add_argument("--generation-timeout", type=int, default=120)
    options = parser.parse_args()
    scope = (options.snapshot, options.document, options.generation)
    if bool(options.tool or options.prompt) != bool(options.request):
        parser.error("--request est requis avec --tool ou --prompt.")
    if options.http_port is None and not compose_enabled() and (options.tool or options.uri) and not all(scope):
        parser.error("--tool et --uri exigent le périmètre complet.")
    if (options.http_port is not None or compose_enabled()) and (
            any(scope) or options.agentic or options.qdrant_port is not None):
        parser.error("En HTTP, le périmètre, le backend et l'activation sont configurés au lancement du serveur.")
    if any(scope) and not (options.tool or options.uri):
        parser.error("Le périmètre documentaire s'applique à --tool et --uri.")
    if options.agentic and options.tool != "run_agentic_rag":
        parser.error("--agentic s'applique à --tool run_agentic_rag.")
    if options.qdrant_port is not None and not options.tool:
        parser.error("--qdrant-port s'applique à --tool.")
    try:
        if options.tool:
            request = json.loads(options.request.read_text(encoding="utf-8-sig"))

            async def invoke():
                return await call_tool(options.tool, request, snapshot=options.snapshot,
                                       document=options.document, generation=options.generation,
                                       agentic=options.agentic, search_timeout=options.search_timeout,
                                       generation_timeout=options.generation_timeout,
                                       qdrant_port=options.qdrant_port, http_port=options.http_port)

            result = anyio.run(invoke)
        elif options.prompt:
            arguments = json.loads(options.request.read_text(encoding="utf-8-sig"))
            async def prompt():
                return await get_prompt(options.prompt, arguments, http_port=options.http_port)

            result = anyio.run(prompt)
        elif options.uri:
            async def read():
                return await read_resource(options.uri, snapshot=options.snapshot,
                                           document=options.document, generation=options.generation,
                                           http_port=options.http_port)

            result = anyio.run(read)
        else:
            async def inspect():
                return await inspect_server(http_port=options.http_port)

            result = anyio.run(inspect)
    except TimeoutError:
        logging.error("Délai de connexion ou de découverte MCP dépassé.")
        return 1
    except Exception:
        if options.http_port is not None:
            logging.error("Échec MCP HTTP. Vérifiez le serveur de diagnostic loopback et sa configuration.")
        elif compose_enabled():
            logging.error("Échec de la connexion au service MCP Compose.")
        else:
            logging.exception("Échec du client MCP STDIO")
        return 1
    # Ce flux est celui du client CLI. Le pipe protocolaire du serveur est distinct.
    print(json.dumps(result, ensure_ascii=True, indent=2, default=lambda value: value.model_dump()))
    return int(result.get("isError", False)
               or (result.get("structuredContent") or {}).get("status") == "technical_error")


if __name__ == "__main__":
    raise SystemExit(main())


async def call_maintenance_tool(name, request, token):
    """Session personnelle: aucun repli sur le jeton de service."""
    if not compose_enabled():
        raise ValueError("La maintenance intégrée nécessite Docker Compose.")
    if not isinstance(token,str) or not 32 <= len(token) <= 128:
        raise ValueError("Jeton personnel invalide.")
    with anyio.fail_after(30):
        async with _http_session("http://maintidoc-mcp/mcp", uds=os.environ["MAINTIDOC_MCP_SOCKET"], token=token) as client:
            result = await client.call_tool(name, {"request": request})
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)
