"""Sessions et limitation des connexions de l'interface Streamlit."""

from collections import deque
from dataclasses import dataclass
from threading import Lock
from time import monotonic

from .authentication import account_id, authenticate
from .audit import audit_event
from .authorization import has_permission
from .config import read_integer

SESSION_SECONDS = read_integer("MAINTIDOC_SESSION_SECONDS", 1800, 1, 86400)
ATTEMPT_WINDOW = 300
ACCOUNT_ATTEMPTS = 5
SERVER_ATTEMPTS = 50
_attempts = deque()
_lock = Lock()


class LoginRateLimited(Exception):
    """Le nombre de tentatives autorisées est atteint."""


@dataclass(frozen=True)
class AuthenticatedSession:
    """Identité vérifiée côté serveur et échéance absolue."""

    username: str
    role: str
    expires_at: float

    def expired(self) -> bool:
        """Vérifier l'échéance avec une horloge monotone."""
        return monotonic() >= self.expires_at

    def allows(self, permission: str) -> bool:
        """Appliquer le RBAC existant à une session encore valide."""
        return not self.expired() and has_permission({"role": self.role}, permission)


def sign_in(username: str, password: str) -> AuthenticatedSession | None:
    """Réserver une tentative avant de vérifier les identifiants existants."""
    username = username.strip()
    if not username or not password or len(username) > 256 or len(password) > 1024:
        audit_event("login", "denied")
        return None
    account = username.casefold()
    with _lock:
        now = monotonic()
        while _attempts and now - _attempts[0][0] >= ATTEMPT_WINDOW:
            _attempts.popleft()
        if (len(_attempts) >= SERVER_ATTEMPTS
                or sum(key == account for _, key in _attempts) >= ACCOUNT_ATTEMPTS):
            audit_event("login", "denied")
            raise LoginRateLimited
        _attempts.append((now, account))
    try:
        user = authenticate(username, password)
    except Exception:
        audit_event("login", "error")
        raise
    if has_permission(user, "rag:query"):
        audit_event("login", "success", user={**user, "id": account_id(user["username"])})
        return AuthenticatedSession(user["username"], user["role"], monotonic() + SESSION_SECONDS)
    audit_event("login", "denied")
    return None
