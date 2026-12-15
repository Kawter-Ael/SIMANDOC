"""Parcours de gouvernance et rejet des résultats calculés après révocation."""

from contextlib import closing, nullcontext
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import sqlite3
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from mcp import MCPError
from mcp.server.mcpserver.exceptions import ToolError
from streamlit.testing.v1 import AppTest

from core.governance import metadata
from core.governance.admin import update_catalog_metadata
from core.mcp_tools import DocumentTools, Scope
from core.security.authentication import accounts
from core.security.streamlit_auth import AuthenticatedSession
from tests.governance_fixture import governed_test_accounts
from ui.auth_ui import SESSION_KEY

DOC = {"document_id": "doc-governance", "name": "Manuel de test", "generation": "gen",
       "source_pdf": "source.pdf", "sha256": "123", "status": "indexed",
       "counts": {"text": 1, "images": 0}}


class GovernanceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.admin = self.enterContext(governed_test_accounts())
        self.tech = accounts("tech-test")[0]
        self.store = Mock()
        self.store.documents.return_value = [DOC]
        self.store.snapshot.side_effect = nullcontext
        source = metadata.DB_PATH.parent / "source.pdf"
        source.write_bytes(b"%PDF-1.4")
        self.store.resolve.return_value = source
        self.store.load.return_value = ([{"id": "P01-TEXT", "page": 1, "type": "texte",
                                          "text": "Extrait de test"}], [], [])

    def view(self, module, call, account, role=None):
        """Exécuter une vue avec un compte temporaire provenant de SQLite."""
        script = f"from {module} import {call.split('(')[0]}\n{call}"
        app = AppTest.from_string(script, default_timeout=20)
        if account:
            app.session_state[SESSION_KEY] = AuthenticatedSession(
                account["username"], role or account["role"], monotonic() + 120)
        return app

    def classify(self, classification, days=365):
        """Enregistrer une politique par le service administratif."""
        return update_catalog_metadata(self.admin, self.store, DOC["document_id"], DOC["generation"],
                                       classification, self.tech["id"], days)

    def test_administration_requires_a_real_document_and_owner(self):
        with self.assertRaises(ValueError):
            update_catalog_metadata(self.admin, self.store, "absent", "gen", "internal", self.tech["id"], 10)
        with self.assertRaises(ValueError):
            update_catalog_metadata(self.admin, self.store, DOC["document_id"], "gen", "internal", 77, 10)
        with self.assertRaises(PermissionError):
            update_catalog_metadata(self.tech, self.store, DOC["document_id"], "gen", "internal", self.tech["id"], 10)
        self.store.resolve.return_value = Path("missing-test-source.pdf")
        with self.assertRaises(ValueError):
            self.classify("internal")
        self.assertIsNone(metadata.get_document_metadata(DOC["document_id"]))

    def test_admin_classifies_legacy_document_in_streamlit(self):
        # Utiliser l’inventaire de test à la frontière de lecture du stockage.
        app = AppTest.from_string(
            "from ui.governance_ui import render_governance\n"
            ""
            "import streamlit as st\nrender_governance(st.session_state['store'], 'test')",
            default_timeout=20,
        )
        app.session_state["store"] = self.store
        app.session_state[SESSION_KEY] = AuthenticatedSession(self.admin["username"], "admin", monotonic() + 120)
        app.run()
        self.assertFalse(app.exception)
        self.assertIn("Non classifié", app.dataframe[0].value["Statut"].tolist())
        self.assertIsNone(metadata.get_document_metadata(DOC["document_id"]))
        next(w for w in app.selectbox if w.label == "Classification").select("internal")
        next(w for w in app.selectbox if w.label == "Responsable").select(self.tech["id"])
        next(w for w in app.button if w.label == "Enregistrer la politique").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(metadata.get_document_metadata(DOC["document_id"])["classification"], "internal")
        with closing(sqlite3.connect(metadata.DB_PATH)) as database:
            self.assertEqual(database.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_streamlit_direct_access_and_expiration(self):
        app = AppTest.from_string(
            "import streamlit as st\nfrom app_storage import render_documents\n"
            "render_documents(st.session_state['store'], 'test')",
            default_timeout=20,
        )
        app.session_state["store"] = self.store
        app.run()
        self.store.load.assert_not_called()
        app.session_state[SESSION_KEY] = AuthenticatedSession(self.tech["username"], "admin", monotonic() + 120)
        app.run()
        self.store.load.assert_not_called()
        self.classify("confidential")
        app.run()
        self.store.load.assert_not_called()
        self.classify("internal")
        app.run()
        self.store.load.assert_called_once_with(DOC["document_id"])
        self.assertFalse(app.get("file_uploader"))
        self.store.load.reset_mock()
        with closing(sqlite3.connect(metadata.DB_PATH)) as db, db:
            db.execute("UPDATE document_governance SET created_at = '2000-01-01T00:00:00+00:00'")
        app.run()
        self.store.load.assert_not_called()

    def test_assistant_rejects_a_policy_changed_during_generation(self):
        self.classify("internal")
        app = self.view("ui.agent_ui", "render_agent()", self.tech)

        def finish(*args):
            """Simuler une révocation après le calcul et avant l’affichage."""
            self.classify("confidential")
            return {"state": {"status": "answered", "response": "réponse privée de test"}}

        with (patch("ui.agent_ui._catalog", return_value=[DOC]),
              patch("ui.agent_ui.open_diagnostic_snapshot", return_value=nullcontext(self.store)),
              patch("ui.agent_ui.agent.create_tool_registry", return_value={}),
              patch("ui.agent_ui.build_multi_agent_graph"),
              patch("ui.agent_ui._progressive_run", side_effect=finish) as run):
            app.run()
            app.chat_input[0].set_value("Comment contrôler le commutateur ?").run()
        run.assert_called_once()
        self.assertFalse(app.exception)
        self.assertNotIn("agent_execution", app.session_state)
        self.assertNotIn("réponse privée de test", str(app))

    def test_mcp_worker_discards_a_result_after_policy_change(self):
        self.classify("internal")
        root = metadata.DB_PATH.parent
        scope = Scope(document_id=DOC["document_id"], generation_id=DOC["generation"])
        tools = DocumentTools(root, scope, principal=lambda: self.tech)
        with patch.object(tools, "active_documents", return_value={DOC["document_id"]: DOC}):
            initial = tools._active(scope)[1]
            self.classify("confidential")
            with self.assertRaisesRegex(ToolError, "document_not_authorized"):
                tools._active(scope)
            self.classify("internal")
            self.assertNotEqual(tools._active(scope)[1], initial)


class AuditPersistenceTests(unittest.TestCase):
    def test_two_processes_share_rotation(self):
        """Conserver toutes les lignes JSON lorsque deux processus font tourner le journal."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "audit.jsonl"
            environment = dict(os.environ, MAINTIDOC_AUDIT_PATH=str(path))
            code = (
                "from core.security import audit\n"
                "audit.MAX_LOG_SIZE=1024\naudit.BACKUP_COUNT=20\n"
                "for _ in range(20): audit.audit_event('document_read', 'success')"
            )
            with (subprocess.Popen([sys.executable, "-B", "-c", code], env=environment) as first,
                  subprocess.Popen([sys.executable, "-B", "-c", code], env=environment) as second):
                self.assertEqual(first.wait(timeout=25), 0)
                self.assertEqual(second.wait(timeout=25), 0)
            records = [json.loads(line) for file in Path(folder).glob("audit.jsonl*")
                       if file.suffix != ".lock" for line in file.read_text(encoding="utf-8").splitlines()]
            self.assertGreater(len(list(Path(folder).glob("audit.jsonl.[0-9]*"))), 0)
            self.assertEqual(len(records), 40)
            self.assertEqual(len({record["event_id"] for record in records}), 40)


class UnauthenticatedStdioTests(unittest.IsolatedAsyncioTestCase):
    async def test_documentary_discovery_requires_authentication(self):
        import os
        from mcp import Client
        from core.mcp_server import create_server

        with patch.dict(os.environ):
            os.environ.pop("MAINTIDOC_MCP_STDIO_TOKEN", None)
            async with Client(create_server(), mode="legacy") as client:
                with self.assertRaises(MCPError) as error:
                    await client.list_tools()
                self.assertEqual(error.exception.code, -32001)
