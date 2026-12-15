"""Exécuter dans le conteneur Streamlit avec un catalogue de test migré."""

from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
import stat
from time import monotonic
import unittest

import httpx2
from streamlit.testing.v1 import AppTest

from core import mcp_client, mcp_server
from core.mcp_resources import CATALOG
from core.mcp_tools import SPECS
from core.mcp_maintenance import SPECS as MAINTENANCE_SPECS
from core.governance import metadata
from core.security.authentication import _database_path, accounts
from core.security.streamlit_auth import AuthenticatedSession
from ui.auth_ui import SESSION_KEY


class ComposeMCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_transport_and_discovery(self):
        socket_path = Path(os.environ["MAINTIDOC_MCP_SOCKET"])
        self.assertTrue(socket_path.is_socket())
        self.assertEqual(stat.S_IMODE(socket_path.stat().st_mode), 0o660)
        reply = await mcp_client.inspect_server()
        self.assertEqual(reply["server"]["name"], "MaintiDoc_SAN")
        self.assertEqual({tool.name for tool in reply["tools"]}, set(SPECS) | set(MAINTENANCE_SPECS) | {"run_agentic_rag"})
        self.assertEqual(len(reply["resource_templates"]), 6)
        self.assertEqual(len(reply["prompts"]), 5)
        self.assertEqual(len((await mcp_client.get_prompt(
            "verification_sources", {"affirmations": "preuve"}
        ))["messages"]), 2)
        self.assertTrue(socket.getaddrinfo("mcp", 8765))
        with socket.socket() as connection:
            connection.settimeout(3)
            with self.assertRaises(OSError):
                connection.connect(("mcp", 8765))
        transport = httpx2.AsyncHTTPTransport(uds=os.environ["MAINTIDOC_MCP_SOCKET"])
        async with httpx2.AsyncClient(transport=transport, trust_env=False) as client:
            unauthenticated = await client.post("http://maintidoc-mcp/mcp", json={})
            self.assertEqual(unauthenticated.status_code, 401)
            token = Path(os.environ["MAINTIDOC_MCP_TOKEN_FILE"]).read_text(encoding="ascii").strip()
            client.headers["Authorization"] = f"Bearer {token}"
            for headers, status in (({"host": "foreign.invalid"}, 421),
                                    ({"origin": "https://foreign.invalid"}, 403)):
                response = await client.post("http://maintidoc-mcp/mcp", json={}, headers=headers)
                self.assertEqual(response.status_code, status)
            oversized = await client.post(
                "http://maintidoc-mcp/mcp", content=b" " * (mcp_server.HTTP_BODY_LIMIT + 1),
                headers={"content-type": "application/json", "accept": "application/json, text/event-stream"},
            )
            self.assertEqual(oversized.status_code, 413)

    async def test_catalog_qdrant_and_agent(self):
        catalog = await mcp_client.read_resource(CATALOG)
        documents = json.loads(catalog["contents"][0]["text"])["documents"]
        self.assertTrue(documents, "Le catalogue Compose de test doit être migré.")
        document = documents[0]
        scope = {key: document[key] for key in ("document_id", "generation_id")}
        metadata = await mcp_client.read_resource(document["metadata_uri"])
        self.assertEqual(json.loads(metadata["contents"][0]["text"])["generation_id"], scope["generation_id"])
        result = await mcp_client.call_tool("search_tables", scope | {"question": "EV-12 capacité"})
        self.assertFalse(result.get("isError"), result)
        items = result["structuredContent"]["items"]
        self.assertTrue(items)
        proof = await mcp_client.call_tool("get_evidence", scope | {"evidence_ids": [items[0]["id"]]})
        self.assertFalse(proof.get("isError"), proof)
        self.assertEqual(proof["structuredContent"]["items"][0]["id"], items[0]["id"])
        for field, value, code in (("document_id", "unknown", "document_not_authorized"),
                                   ("generation_id", "stale", "stale_generation")):
            rejected = await mcp_client.call_tool("get_evidence", scope | {
                field: value, "evidence_ids": ["P06-TEXT"],
            })
            self.assertTrue(rejected["isError"])
            self.assertIn(code, rejected["content"][0]["text"])
        agent = await mcp_client.call_tool("run_agentic_rag", scope | {"question": "Comment faire ?"}, timeout=45)
        self.assertEqual(agent["structuredContent"]["status"], "clarification", agent)

    def test_governance_database_integrity(self):
        """Contrôler la base ouverte par Streamlit et la visibilité depuis MCP."""
        with closing(sqlite3.connect(metadata.DB_PATH)) as database:
            self.assertEqual(database.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertGreater(database.execute("SELECT count(*) FROM document_governance").fetchone()[0], 0)
        uri = _database_path().resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as database:
            self.assertEqual(database.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_streamlit_exchange_uses_compose(self):
        app = AppTest.from_string(
            "from ui.mcp_test_ui import render_mcp_test\nrender_mcp_test()", default_timeout=15,
        )
        admin = next(account for account in accounts() if account["role"] == "admin")
        app.session_state[SESSION_KEY] = AuthenticatedSession(admin["username"], "admin", monotonic() + 120)
        app.run()
        self.assertFalse(app.exception)
        app.button(key="mcp-diag-discovery").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(button.key == "mcp-run-agent" for button in app.button))


if __name__ == "__main__":
    unittest.main(verbosity=2)
