"""Tests UI MCP, avec AppTest et une sélection d'échanges STDIO réels."""

from contextlib import asynccontextmanager, nullcontext
import json
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from ui import mcp_test_ui as ui
from tests.test_streamlit_security import as_admin
from tests.governance_fixture import governed_test_accounts


def page():
    return as_admin(AppTest.from_string(
        "from ui.mcp_test_ui import render_mcp_test\nrender_mcp_test()", default_timeout=45
    )).run()


class McpPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Préparer les politiques et le compte du diagnostic."""
        cls.admin = cls.enterClassContext(governed_test_accounts(ui._catalog()))

    def _perform(self, *args, **kwargs):
        """Injecter un compte vérifié pour les appels unitaires hors de Streamlit."""
        with (patch.object(ui, "current_user", return_value=self.admin),
              patch.object(ui, "require_permission")):
            return ui.perform(*args, **kwargs)

    def test_sidebar_contains_old_pages_and_mcp_does_not_open_live_store(self):
        import streamlit as st
        from ui import storage_management_ui

        observed = {"links": []}
        navigation = st.navigation
        page_link = st.page_link

        def capture(pages, **options):
            observed.update(position=options["position"], pages=pages)
            return navigation(pages, **options)

        def capture_link(page, **options):
            observed["links"].append(page.url_path)
            return page_link(page, **options)

        # L'assistant initial utilise normalement la gestion documentaire. Ce test
        # force la route MCP et vérifie que son affichage n'ouvre pas le magasin.
        app = as_admin(AppTest.from_file(str(ui.mcp_client.PROJECT_ROOT / "app_storage.py"),
                                         default_timeout=30))
        app._page_hash = calc_hash("test-mcp")
        with (patch.object(st, "navigation", side_effect=capture),
              patch.object(st, "page_link", side_effect=capture_link),
              patch.object(storage_management_ui, "render_local_storage",
                           side_effect=AssertionError("ouverture de l'original"))):
            app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Maintenance MCP")
        self.assertEqual(observed["position"], "hidden")
        self.assertTrue({"", "documents", "analyse", "test-mcp"} <= set(observed["links"]), observed["links"])
        self.assertEqual({entry.url_path for group in observed["pages"].values() for entry in group},
                         {"", "<lambda>", "documents", "analyse", "test-mcp",
                          "evaluation", "gouvernance", "test-docker", "configuration"})

    def test_real_ui_discovery_tool_resource_and_prompt(self):
        app = page()
        self.assertFalse(app.exception)
        app.button(key="mcp-diag-connection").click().run()
        app.button(key="mcp-diag-availability").click().run()
        app.button(key="mcp-diag-discovery").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state[ui.STATE]["connection"]["result"]["protocol"], "2025-11-25")
        self.assertEqual(ui._loose_status(app.session_state[ui.STATE]["availability"]), "réussi")
        app.selectbox(key="mcp-tool").select("search_tables").run()
        app.text_input(key="mcp-argument-search_tables-question").set_value("EV-12 capacité")
        app.button(key="mcp-execute-tool").click().run()
        receipt = app.session_state[ui.STATE]["tool_result"]
        self.assertEqual(receipt["method"], "tools/call")
        self.assertTrue(receipt["result"]["structuredContent"]["items"])
        app.selectbox(key="mcp-resource").select("metadata").run()
        app.button(key="mcp-read-resource").click().run()
        content = app.session_state[ui.STATE]["resource_result"]["result"]["contents"][0]
        self.assertIn("document_id", json.loads(content["text"]))
        app.selectbox(key="mcp-prompt").select("verification_sources").run()
        app.text_area(key="mcp-prompt-verification_sources-affirmations").set_value("Le débit est de 16 Gbit/s.")
        app.button(key="mcp-get-prompt").click().run()
        self.assertFalse(app.exception)
        data = app.session_state[ui.STATE]["prompt_result"]["result"]
        self.assertIn("16 Gbit/s", data["messages"][1]["content"]["text"])
        app.button(key="mcp-close").click().run()
        self.assertEqual(app.session_state[ui.STATE], {})

    def test_configuration_change_drops_old_receipts_and_isolates_sessions(self):
        def mocked(method, args, settings, scoped=False):
            return {"method": method, "arguments": args, "seconds": 0.01, "result": {
                "server": {"name": "Simulation", "version": "test"}, "protocol": "simulation"}}

        with patch.object(ui, "perform", side_effect=mocked):
            one, two = page(), page()
            one.button(key="mcp-diag-connection").click().run()
            self.assertIn("connection", one.session_state[ui.STATE])
            self.assertEqual(two.session_state[ui.STATE], {})
            one.radio(key="mcp-backend").set_value("Server").run()
            self.assertEqual(one.session_state[ui.STATE], {})
            one.button(key="mcp-diag-connection").click().run()
            documents = list(ui._catalog())
            one.selectbox(key="mcp-document").select(documents[1]).run()
            self.assertEqual(one.session_state[ui.STATE], {})

    def test_abstention_and_deadline_remain_distinct_and_unpublished(self):
        for data, expected in (
            ({"status": "abstention", "answer": "BROUILLON", "reason": "search_limit"}, "Abstention"),
            ({"status": "technical_error", "error": "generation_deadline_exceeded"}, "Délai dépassé"),
        ):
            async def reply(*args, **kwargs):
                return {"structuredContent": dict(data)}

            settings = {"session_timeout": 195, "document": None, "search_timeout": 60,
                        "generation_timeout": 60}
            with patch.object(ui, "_exchange", reply):
                receipt = self._perform("tools/call", {"name": ui.AGENT}, settings)
            self.assertNotIn("answer", receipt["result"]["structuredContent"])
            script = ("from ui.mcp_test_ui import _display_tool\n"
                      f"_display_tool({receipt!r}, agentic=True)")
            app = AppTest.from_string(script).run()
            self.assertFalse(app.exception)
            self.assertTrue(any(expected in item.value for item in app.warning))

    def test_client_context_closes_for_protocol_error(self):
        from mcp import MCPError

        events = []
        class FailingClient:
            async def get_prompt(self, **kwargs):
                raise MCPError(-32602, "invalid_prompt_arguments")

        @asynccontextmanager
        async def client(**options):
            events.append("open")
            try:
                yield FailingClient()
            finally:
                events.append("closed")

        with patch.object(ui.mcp_client, "create_client", client):
            receipt = self._perform("prompts/get", {"name": "test"}, {"session_timeout": 30})
        self.assertEqual(events, ["open", "closed"])
        self.assertEqual(receipt["result"]["protocol_error"], -32602)

    def test_agentic_budgets_are_forwarded_and_early_session_timeout_is_avoided(self):
        from pathlib import Path

        with patch.object(ui, "current_user", return_value=self.admin):
            document = next(iter(ui._visible_catalog().values()))
        observed = {}

        async def exchange(options, method, arguments, timeout):
            observed.update(options=options, timeout=timeout)
            return {"structuredContent": {"status": "clarification"}}

        settings = {"backend": "Server", "port": 49333, "document": document, "agentic": True,
                    "search_timeout": 60, "generation_timeout": 180, "session_timeout": 30}
        root = Path("copie")
        with (patch.object(ui, "_snapshot", return_value=nullcontext(root)),
              patch.object(ui, "_exchange", exchange)):
            self._perform("tools/call", {"name": ui.AGENT}, settings, scoped=True)
        self.assertEqual(observed["timeout"], 450)
        self.assertEqual(observed["options"]["search_timeout"], 60)
        self.assertEqual(observed["options"]["generation_timeout"], 180)
        self.assertEqual(observed["options"]["qdrant_port"], 49333)

    def test_agentic_smoke_button_requires_opt_in_and_calls_real_stdio(self):
        app = page()
        self.assertEqual(app.checkbox(key="mcp-agentic").label, "Activer le RAG agentique via MCP (mode test)")
        self.assertFalse(app.checkbox(key="mcp-agentic").value)
        self.assertTrue(app.button(key="mcp-smoke-agent").disabled)
        app.checkbox(key="mcp-agentic").set_value(True).run()
        self.assertFalse(app.button(key="mcp-smoke-agent").disabled)
        timeout = app.selectbox(key="mcp-generation-timeout")
        self.assertEqual(timeout.options, ["60", "120", "180"])
        timeout.select(180).run()
        with patch.object(ui, "perform", wraps=ui.perform) as calls:
            app.button(key="mcp-smoke-agent").click().run()
        self.assertFalse(app.exception)
        agent = next(call for call in calls.call_args_list if call.args[0] == "tools/call")
        self.assertTrue(agent.args[2]["agentic"])
        self.assertEqual(agent.args[2]["generation_timeout"], 180)
        self.assertEqual(app.session_state[ui.STATE]["smoke"][0]["statut"], "réussi")
        app.checkbox(key="mcp-agentic").set_value(False).run()
        self.assertTrue(app.button(key="mcp-smoke-agent").disabled)
        self.assertEqual(app.session_state[ui.STATE], {})
