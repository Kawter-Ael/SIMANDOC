"""Adaptation de l'authentification SQLite au transport HTTP du SDK MCP."""

from contextvars import ContextVar
import os
from sqlite3 import Error as DatabaseError

import anyio
from mcp import MCPError
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken

from .authorization import has_permission
from .mcp_auth import authenticate_token, authenticate_token_hash, hash_token, is_maintenance_token_hash
from .authentication import account_id
from .audit import audit_event

_request_token = ContextVar("maintidoc_mcp_request_token", default=None)


def document_principal():
    """Résoudre le compte du jeton de la requête sur le serveur."""
    token_hash = _request_token.get()
    principal = authenticate_token_hash(token_hash) if token_hash else None
    return {**principal, "id": account_id(principal["username"])} if principal else None


_PERMISSIONS = {
    "tools/list": "rag:query",
    "tools/call": "rag:query",
    "prompts/list": "rag:query",
    "prompts/get": "rag:query",
    "resources/list": "documents:read",
    "resources/templates/list": "documents:read",
    "resources/read": "documents:read",
}
_PROTOCOL_METHODS = {"initialize", "ping", "notifications/initialized", "notifications/cancelled",
                     "notifications/progress"}


class SQLiteTokenVerifier:
    """Vérifier le jeton à chaque requête HTTP et lier la session à son empreinte."""

    async def verify_token(self, token: str) -> AccessToken | None:
        """Transmettre une identité au SDK sans lui conserver le jeton brut."""
        try:
            principal = await anyio.to_thread.run_sync(authenticate_token, token)
        except (DatabaseError, OSError):
            return None
        if principal is None:
            return None
        return AccessToken(token="", client_id=hash_token(token), subject=principal["username"],
                           scopes=[], claims={"role": principal["role"]})


def audit_http_authentication(app):
    """Journaliser les refus HTTP émis avant la réception d’une méthode MCP."""
    async def audited(scope, receive, send):
        """Observer le statut de la réponse HTTP sans capter les en-têtes."""
        async def send_audited(message):
            """Consigner le refus sans lire le jeton ou le corps de la requête."""
            if message["type"] == "http.response.start" and message["status"] == 401:
                await anyio.to_thread.run_sync(audit_event, "mcp_call", "denied")
            await send(message)
        await app(scope, receive, send_audited)

    return audited


def authorize_operations(query_tools, *, stdio=False, maintenance_tools=()):
    """Construire le contrôle RBAC des opérations MCP avant les validations métier."""
    async def check(ctx, call_next):
        """Utiliser l'identité de cette requête et refuser les méthodes non autorisées."""
        if ctx.method in _PROTOCOL_METHODS:
            return await call_next(ctx)
        request = ctx.request
        user = request.scope.get("user") if request is not None else None
        token_hash = user.access_token.client_id if isinstance(user, AuthenticatedUser) else None
        if stdio:
            token = os.getenv("MAINTIDOC_MCP_STDIO_TOKEN")
            if token and 32 <= len(token) <= 128:
                token_hash = hash_token(token)
        scope = _request_token.set(token_hash)
        principal = None
        status = "error"
        name = None
        try:
            principal = await anyio.to_thread.run_sync(document_principal)
            if principal is None:
                raise MCPError(-32001, "authentication_required")
            permission = _PERMISSIONS.get(ctx.method)
            if permission is None:
                raise MCPError(-32601, "method_not_found")
            if not has_permission(principal, permission):
                raise MCPError(-32003, "permission_denied")
            if ctx.method == "tools/call":
                requested = (ctx.params or {}).get("name")
                if (not isinstance(requested, str) or requested not in query_tools
                        or not has_permission(principal, "documents:read")):
                    raise MCPError(-32003, "permission_denied")
                name = requested
                if name in maintenance_tools:
                    permission = ("maintenance:read" if name in {"get_equipment_history", "get_open_tickets"}
                                  else "maintenance:create")
                    if not has_permission(principal, permission) or not await anyio.to_thread.run_sync(is_maintenance_token_hash, token_hash):
                        raise MCPError(-32003, "permission_denied")
            result = await call_next(ctx)
            if await anyio.to_thread.run_sync(document_principal) != principal:
                raise MCPError(-32003, "permission_denied")
            status = "error" if getattr(result, "is_error", False) else "success"
            return result
        except MCPError as error:
            status = "denied" if error.code in {-32001, -32003} else "error"
            raise
        finally:
            _request_token.reset(scope)
            audit_event("mcp_call", status, user=principal, tool=name)
    return check
