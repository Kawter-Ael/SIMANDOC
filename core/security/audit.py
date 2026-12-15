
"""Journalisation et traçabilité de MaintiDoc SAN."""

import os
import json
import logging
import re

from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from threading import Lock
from uuid import uuid4

# 1. Configuration du stockage des journaux.

AUDIT_PATH = Path(
    os.getenv(
        "MAINTIDOC_AUDIT_PATH",
        str(Path(__file__).resolve().parents[2] / "private" / "logs" / "audit.jsonl")
    )
)

MAX_LOG_SIZE = 5 * 1024 * 1024

BACKUP_COUNT = 5

_logger_lock = Lock()

# 2. Événements autorisés.

EVENTS = frozenset({
    "login",
    "logout",
    "rag_query",
    "direct_query",
    "mcp_call",
    "document_index",
    "document_delete",
    "access_denied",
    "prompt_injection",
    "token_created",
    "token_revoked",
    "technical_error",
    "document_read",
    "classification_changed",
    "owner_changed",
    "retention_changed",
})

# 3. États possibles.

STATUSES = frozenset({
    "success",
    "denied",
    "error",
})

# 4. Initialisation du logger.

@contextmanager
def rotation_lock(path):
    """Sérialiser l’écriture et la rotation entre les processus."""
    with open(path, "a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


class ProcessSafeAuditHandler(RotatingFileHandler):
    """Fermer le fichier après chaque écriture pour respecter la rotation externe."""

    def emit(self, record):
        """Écrire et fermer le journal sous verrou interprocessus."""
        with rotation_lock(self.baseFilename + ".lock"):
            try:
                super().emit(record)
            finally:
                if self.stream is not None:
                    self.stream.close()
                    self.stream = None


def get_audit_logger():

    with _logger_lock:

        logger = logging.getLogger(
            "maintidoc.audit"
        )

        for handler in list(logger.handlers):
            if isinstance(handler, ProcessSafeAuditHandler) and Path(handler.baseFilename) != AUDIT_PATH.resolve():
                logger.removeHandler(handler)
                handler.close()

        if not logger.handlers:

            AUDIT_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            handler = ProcessSafeAuditHandler(
                AUDIT_PATH,
                maxBytes=MAX_LOG_SIZE,
                backupCount=BACKUP_COUNT,
                encoding="utf-8",
                delay=True,
            )

            handler.setFormatter(
                logging.Formatter("%(message)s")
            )

            logger.addHandler(handler)

            logger.setLevel(logging.INFO)

            logger.propagate = False

        return logger

# 5. Validation des identifiants techniques.

def safe_identifier(value):

    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError("Identifiant invalide.")

    if not re.fullmatch(
        r"[a-zA-Z0-9_.:-]{1,256}",
        value
    ):
        raise ValueError("Identifiant invalide.")

    return value

# 6. Enregistrer un événement.

def audit_event(
    event,
    status,
    *,
    user=None,
    document_id=None,
    tool=None,
    request_id=None,
):

    if event not in EVENTS:
        raise ValueError("Evenement non autorise.")

    if status not in STATUSES:
        raise ValueError("Statut non autorise.")

    user = user if user is not None else {}

    user_id = user.get("id")

    if user_id is not None:
        if type(user_id) is not int:
            raise ValueError("Utilisateur invalide.")

    role = user.get("role")

    if role not in (None, "admin", "technicien"):
        raise ValueError("Role invalide.")

    record = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "event_id": str(uuid4()),

        "request_id": safe_identifier(request_id),

        "event": event,

        "status": status,

        "user_id": user_id,

        "role": role,

        "document_id": safe_identifier(
            document_id
        ),

        "tool": safe_identifier(tool),
    }

    logger = get_audit_logger()

    message = json.dumps(
        record,
        ensure_ascii=False
    )

    logger.info(message)

    return record