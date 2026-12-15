_PERMISSIONS = {
    "technicien": {"rag:query", "documents:read", "maintenance:read", "maintenance:create"},
    "admin": {"rag:query", "documents:read", "documents:index", "documents:manage",
              "diagnostics:run", "users:manage", "maintenance:read", "maintenance:create"},
}


def has_permission(user: dict | None, permission: str) -> bool:
    return bool(user and permission in _PERMISSIONS.get(user.get("role"), ()))
def require_permission(user, permission):
    """Bloquer une opération non autorisée."""

    if not has_permission(user, permission):
        raise PermissionError(
            "Accès non autorisé."
        )