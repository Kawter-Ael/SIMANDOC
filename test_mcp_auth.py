"""Tests des jetons MCP sur une base SQLite temporaire."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.security.authentication import create_user
from core.security import mcp_auth
from scripts import create_mcp_token, revoke_mcp_token


class McpAuthTests(unittest.TestCase):
    def setUp(self):
        """Isoler la base de comptes et préparer un jeton de technicien."""
        directory = self.enterContext(TemporaryDirectory())
        self.directory = Path(directory)
        path = self.directory / "users.sqlite3"
        self.enterContext(patch.dict(os.environ, MAINTIDOC_USERS_DB=str(path)))
        create_user("technicien-test", "mot de passe de test", "technicien")
        self.token = mcp_auth.create_token("technicien-test")

    def test_valid_token_identifies_user(self):
        self.assertEqual(mcp_auth.authenticate_token(self.token), {
            "username": "technicien-test", "role": "technicien",
        })

    def test_unknown_token_is_rejected(self):
        self.assertIsNone(mcp_auth.authenticate_token("x" * 43))

    def test_technician_can_query_but_cannot_index(self):
        self.assertEqual(mcp_auth.authorize_mcp(self.token, "rag:query")["role"], "technicien")
        with self.assertRaises(PermissionError):
            mcp_auth.authorize_mcp(self.token, "documents:index")

    def test_expired_token_is_rejected(self):
        expiration = mcp_auth.time.time() + mcp_auth.TOKEN_DURATION
        with patch.object(mcp_auth.time, "time", return_value=expiration):
            self.assertIsNone(mcp_auth.authenticate_token(self.token))

    def test_revoked_token_is_rejected(self):
        mcp_auth.revoke_token(self.token)
        self.assertIsNone(mcp_auth.authenticate_token(self.token))

    def test_cli_provisions_and_revokes_without_displaying_token(self):
        output = StringIO()
        with (patch("sys.argv", ["create_mcp_token"]),
              patch.object(Path, "home", return_value=self.directory),
              patch("builtins.input", return_value="technicien-test"),
              patch.object(create_mcp_token, "getpass", return_value="mot de passe de test"),
              redirect_stdout(output)):
            self.assertEqual(create_mcp_token.main(), 0)
        (secret_file,) = (self.directory / ".maintidoc").glob("*.token")
        token = secret_file.read_text(encoding="ascii").strip()
        self.assertNotIn(token, output.getvalue())
        self.assertIsNotNone(mcp_auth.authenticate_token(token))
        with (patch("sys.argv", ["revoke_mcp_token"]),
              patch.object(revoke_mcp_token, "getpass", return_value=token),
              redirect_stdout(output)):
            self.assertEqual(revoke_mcp_token.main(), 0)
        self.assertIsNone(mcp_auth.authenticate_token(token))
        self.assertNotIn(token, output.getvalue())

    def test_account_revocation_leaves_other_accounts_active(self):
        create_user("admin-test", "mot de passe de test admin", "admin")
        admin_token = mcp_auth.create_token("admin-test")
        with (patch("sys.argv", ["revoke_mcp_token", "--account"]),
              patch("builtins.input", return_value="technicien-test"),
              patch.object(revoke_mcp_token, "getpass", return_value="mot de passe de test"),
              redirect_stdout(StringIO())):
            self.assertEqual(revoke_mcp_token.main(), 0)
        self.assertIsNone(mcp_auth.authenticate_token(self.token))
        self.assertIsNotNone(mcp_auth.authenticate_token(admin_token))


if __name__ == "__main__":
    unittest.main(verbosity=2)
