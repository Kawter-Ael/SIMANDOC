"""Comptes et politiques temporaires des tests d’intégration."""

from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.governance import metadata
from core.security import audit
from core.security.authentication import accounts, create_user
from core.security.mcp_auth import create_token


@contextmanager
def governed_test_accounts(document_ids=()):
    """Préparer des comptes et un catalogue de test sans écrire dans les bases réelles."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        paths = {"MAINTIDOC_USERS_DB": str(root / "users.db"),
                 "MAINTIDOC_GOVERNANCE_DB": str(root / "governance.db"),
                 "MAINTIDOC_AUDIT_PATH": str(root / "audit.jsonl"),
                 "MAINTIDOC_MCP_TOKEN_FILE": str(root / "test.token")}
        with (patch.dict(os.environ, paths),
              patch.object(metadata, "DB_PATH", Path(paths["MAINTIDOC_GOVERNANCE_DB"])),
              patch.object(audit, "AUDIT_PATH", Path(paths["MAINTIDOC_AUDIT_PATH"]))):
            create_user("admin-test", "mot de passe de test", "admin")
            create_user("tech-test", "mot de passe de test", "technicien")
            admin = accounts("admin-test")[0]
            token = create_token("tech-test")
            Path(paths["MAINTIDOC_MCP_TOKEN_FILE"]).write_text(token, encoding="ascii")
            for document_id in document_ids:
                metadata.set_document_metadata(admin, document_id, "internal", admin["id"])
            with patch.dict(os.environ, MAINTIDOC_MCP_STDIO_TOKEN=token):
                yield admin
