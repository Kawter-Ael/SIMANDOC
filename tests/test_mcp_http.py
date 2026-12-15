"""Intégration HTTP réelle sur boucle locale et copie de diagnostic."""

from contextlib import closing, contextmanager
import os
from pathlib import Path
import signal
import sqlite3
import socket
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter, sleep
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

import httpx2
from mcp import MCPError

from core.governance import metadata
from core.security.authentication import accounts
from core import mcp_client, mcp_resources, mcp_server, mcp_tools
from core.security.authentication import create_user
from core.security import mcp_auth
from tests.governance_fixture import governed_test_accounts

if __package__:
    from .test_mcp import copy_diagnostic_snapshot
else:
    from test_mcp import copy_diagnostic_snapshot


def socket_loopback():
    endpoint = socket.socket()
    endpoint.bind(("127.0.0.1", 0))
    return endpoint


@contextmanager
def running_http_server(root, scope, *, port=None, agentic=False, generation_timeout=120, maintenance=False):
    if port is None:
        with socket_loopback() as reserved:
            port = reserved.getsockname()[1]
    else:
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", port))
    endpoint = f"http://127.0.0.1:{port}/mcp"
    arguments = ["-B", "-m", "core.mcp_server", "--transport", "streamable-http", "--http-port", str(port),
                 "--snapshot", str(root), "--document", scope["document_id"], "--generation", scope["generation_id"]]
    if maintenance:
        arguments += ["--maintenance"]
    if agentic:
        arguments += ["--agentic", "--generation-timeout", str(generation_timeout)]
    with TemporaryFile() as log:
        start = perf_counter()
        process = subprocess.Popen([str(mcp_client.LAB1_PYTHON), *arguments], cwd=mcp_client.PROJECT_ROOT,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            deadline = start + 35
            while perf_counter() < deadline and process.poll() is None:
                try:
                    with urlopen(endpoint, timeout=1):
                        break
                except HTTPError as error:
                    # GET exige une session, mais une réponse HTTP confirme le démarrage.
                    error.close()
                    break
                except OSError:
                    sleep(0.1)
            else:
                raise RuntimeError(f"Démarrage du serveur HTTP de test impossible (code {process.poll()}).")
            yield port, perf_counter() - start
        finally:
            if process.poll() is None:
                try:
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)


class HttpMcpTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory(prefix="maintidoc-http-tests-"))
        cls.root = Path(directory)
        cls.scope = copy_diagnostic_snapshot(cls.root)
        cls.enterClassContext(governed_test_accounts([cls.scope["document_id"]]))
        token_file = cls.root / "client.token"
        cls.enterClassContext(patch.dict(os.environ, {
            "MAINTIDOC_USERS_DB": str(cls.root / "users.sqlite3"),
            "MAINTIDOC_MCP_TOKEN_FILE": str(token_file),
        }))
        create_user("admin-test", "secret administrateur de test", "admin")
        create_user("mcp-technicien-test", "secret de test local", "technicien")
        cls.token = mcp_auth.create_token("mcp-technicien-test")
        token_file.write_text(cls.token, encoding="ascii")
        cls.port, _ = cls.enterClassContext(running_http_server(cls.root, cls.scope))
        cls.endpoint = f"http://127.0.0.1:{cls.port}/mcp"

    async def test_real_http_methods_and_document_authorization(self):
        async with mcp_client.create_http_client(self.port) as client:
            self.assertEqual(client.protocol_version, "2025-11-25")
            self.assertEqual(client.server_info.name, "MaintiDoc_SAN")
            self.assertEqual({t.name for t in (await client.list_tools()).tools}, set(mcp_tools.SPECS))
            result = await client.call_tool("search_tables", {"request": self.scope | {"question": "EV-12 capacité"}})
            self.assertFalse(result.is_error)
            self.assertTrue(result.structured_content["items"])
            rejected = await client.call_tool("get_evidence", {"request": self.scope | {
                "document_id": "outside", "evidence_ids": ["P06-TEXT"],
            }})
            self.assertTrue(rejected.is_error)
            self.assertIn("document_not_authorized", rejected.content[0].text)
            stale = await client.call_tool("get_evidence", {"request": self.scope | {
                "generation_id": "old", "evidence_ids": ["P06-TEXT"],
            }})
            self.assertTrue(stale.is_error)
            self.assertIn("stale_generation", stale.content[0].text)
            with self.assertRaisesRegex(MCPError, "invalid_arguments"):
                await client.call_tool("search_tables", {"request": self.scope})
            self.assertEqual(len((await client.list_resources()).resources), 1)
            self.assertEqual(len((await client.list_resource_templates()).resource_templates), 6)
            self.assertIn(self.scope["generation_id"], (await client.read_resource(mcp_resources.CATALOG)).contents[0].text)
            with self.assertRaisesRegex(MCPError, "document_not_authorized"):
                await client.read_resource(mcp_resources.uri_for(
                    mcp_tools.Scope(**(self.scope | {"document_id": "outside"})), "metadata"
                ))
            self.assertEqual(len((await client.list_prompts()).prompts), 5)
            rendered = await client.get_prompt("verification_sources", {"affirmations": "preuve"})
            self.assertEqual(len(rendered.messages), 2)

    async def test_maintenance_personal_token_and_human_approval(self):
        from core import maintenance
        from core.mcp_maintenance import SPECS as business_specs
        personal = mcp_auth.create_token("mcp-technicien-test", maintenance=True)
        principal = accounts("mcp-technicien-test")[0]
        with patch.dict(os.environ, {"MAINTIDOC_MAINTENANCE_DB": str(self.root / "business-test.db")}):
            with running_http_server(self.root, self.scope, maintenance=True) as (port, _):
                url = f"http://127.0.0.1:{port}/mcp"
                async with mcp_client._http_session(url, token=self.token) as service:
                    with self.assertRaisesRegex(MCPError, "permission_denied"):
                        await service.call_tool("get_open_tickets", {"request": {"equipment_id": "SAN-TEST"}})
                async with mcp_client._http_session(url, token=personal) as client:
                    advertised = {t.name: t for t in (await client.list_tools()).tools}
                    self.assertTrue(set(business_specs) <= advertised.keys())
                    for name in business_specs:
                        self.assertIsNotNone(advertised[name].model_dump(by_alias=True).get("outputSchema"), name)
                    reply = await client.call_tool("prepare_ticket", {"request": {"equipment_id": "SAN-TEST", "description": "Port hors service", "request_id": "req-1"}})
                    self.assertFalse(reply.is_error)
                    draft = reply.structured_content
                    self.assertIsInstance(draft, dict, 'prepare_ticket must return structured content')
                    self.assertEqual(draft['state'], 'pending')
                    args = {"request": {"draft_id": draft["draft_id"]}}
                    self.assertTrue((await client.call_tool("create_ticket", args)).is_error)
                    maintenance.decide_ticket(principal, draft["draft_id"], draft["equipment_id"], draft["description"], True)
                    first = await client.call_tool("create_ticket", args)
                    self.assertFalse(first.is_error)
                    self.assertIsInstance(first.structured_content, dict)
                    self.assertEqual(first.structured_content['status'], 'open')
                    second = await client.call_tool("create_ticket", args)
                    self.assertFalse(second.is_error)
                    self.assertEqual(first.structured_content, second.structured_content)
                    history = await client.call_tool("get_equipment_history", {"request": {"equipment_id": "SAN-TEST"}})
                    self.assertFalse(history.is_error)
                    self.assertIsInstance(history.structured_content, dict)
                    self.assertEqual(len(history.structured_content["items"]), 1)
                    opened = await client.call_tool("get_open_tickets", {"request": {"equipment_id": "SAN-TEST"}})
                    self.assertFalse(opened.is_error)
                    self.assertIsInstance(opened.structured_content, dict)
                    self.assertEqual(opened.structured_content['items'], history.structured_content['items'])

    async def test_policy_changes_on_open_http_session(self):
        """Rejeter les identifiants directs après un changement de politique."""
        admin = accounts("admin-test")[0]
        doc_id = self.scope["document_id"]
        original = metadata.get_document_metadata(doc_id)
        request = self.scope | {"question": "EV-12 capacité"}
        try:
            async with mcp_client.create_http_client(self.port) as client:
                for policy in ("confidential", "expired", "unclassified"):
                    with self.subTest(policy=policy):
                        if policy == "confidential":
                            metadata.set_document_metadata(admin, doc_id, "confidential", admin["id"])
                        else:
                            with closing(sqlite3.connect(metadata.DB_PATH)) as db, db:
                                if policy == "expired":
                                    db.execute("UPDATE document_governance SET classification = 'internal', "
                                               "created_at = '2000-01-01T00:00:00+00:00' WHERE document_id = ?", (doc_id,))
                                else:
                                    db.execute("DELETE FROM document_governance WHERE document_id = ?", (doc_id,))
                        reply = await client.call_tool("search_tables", {"request": request})
                        self.assertTrue(reply.is_error)
                        self.assertIn("document_not_authorized", reply.content[0].text)
                        with self.assertRaisesRegex(MCPError, "document_not_authorized"):
                            await client.read_resource(mcp_resources.uri_for(mcp_tools.Scope(**self.scope), "metadata"))
        finally:
            with closing(sqlite3.connect(metadata.DB_PATH)) as db, db:
                db.execute("INSERT OR REPLACE INTO document_governance VALUES (?, ?, ?, ?, ?, ?, ?)",
                           tuple(original.values()))

    async def test_agentic_rag_via_authenticated_http(self):
        with running_http_server(self.root, self.scope, agentic=True) as (port, _):
            result = await mcp_client.call_tool(
                "run_agentic_rag", self.scope | {"question": "Comment faire ?"}, timeout=45, http_port=port
            )
        self.assertFalse(result.get("isError"))
        self.assertEqual(result["structuredContent"]["status"], "clarification")
        self.assertEqual(result["structuredContent"]["nodes"], ["analyze", "clarify", "finalize"])

    async def test_raw_http_policy_and_independent_sessions(self):
        request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "test-http-brut", "version": "1"},
        }}
        headers = {"accept": "application/json, text/event-stream", "content-type": "application/json",
                   "authorization": f"Bearer {self.token}"}
        async with httpx2.AsyncClient(trust_env=False, timeout=5) as client:
            for extra, expected in (({"origin": "https://foreign.invalid"}, 403),
                                    ({"host": "unexpected.invalid"}, 421)):
                response = await client.post(self.endpoint, json=request, headers=headers | extra)
                self.assertEqual(response.status_code, expected)
            huge = await client.post(self.endpoint, content=b" " * (mcp_server.HTTP_BODY_LIMIT + 1),
                                     headers=headers)
            self.assertEqual(huge.status_code, 413)

            async def initialize():
                reply = await client.post(self.endpoint, json=request, headers=headers)
                self.assertEqual(reply.status_code, 200)
                return headers | {"mcp-session-id": reply.headers["mcp-session-id"],
                                  "mcp-protocol-version": "2025-11-25"}

            first, second = await initialize(), await initialize()
            self.assertNotEqual(first["mcp-session-id"], second["mcp-session-id"])
            another_token = mcp_auth.create_token("mcp-technicien-test")
            foreign = await client.delete(self.endpoint, headers=first | {
                "authorization": f"Bearer {another_token}",
            })
            self.assertEqual(foreign.status_code, 404)
            ended = await client.delete(self.endpoint, headers=first)
            self.assertIn(ended.status_code, (200, 204))
            ping = {"jsonrpc": "2.0", "id": 2, "method": "ping"}
            gone = await client.post(self.endpoint, json=ping, headers=first)
            self.assertEqual(gone.status_code, 404)
            await client.delete(self.endpoint, headers=second)
            full = [await initialize() for _ in range(mcp_server.HTTP_SESSIONS)]
            try:
                refused = await client.post(self.endpoint, json=request, headers=headers)
                self.assertEqual(refused.status_code, 503)
            finally:
                for session in full:
                    await client.delete(self.endpoint, headers=session)

    async def test_http_rejects_missing_invalid_expired_and_revoked_tokens(self):
        revoked = mcp_auth.create_token("mcp-technicien-test")
        mcp_auth.revoke_token(revoked)
        with patch.object(mcp_auth.time, "time", return_value=mcp_auth.time.time() - mcp_auth.TOKEN_DURATION - 1):
            expired = mcp_auth.create_token("mcp-technicien-test")
        async with httpx2.AsyncClient(trust_env=False, timeout=5) as client:
            for candidate in (None, "x" * 43, expired, revoked):
                headers = {"authorization": f"Bearer {candidate}"} if candidate else {}
                for method in ("POST", "GET", "DELETE"):
                    response = await client.request(method, self.endpoint, headers=headers)
                    self.assertEqual(response.status_code, 401)
                    self.assertIn("Bearer", response.headers["www-authenticate"])
                    if candidate:
                        self.assertNotIn(candidate, response.text)

    async def test_revocation_takes_effect_on_an_open_session(self):
        token = mcp_auth.create_token("mcp-technicien-test")
        request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "test-revocation", "version": "1"},
        }}
        headers = {"accept": "application/json, text/event-stream", "content-type": "application/json",
                   "authorization": f"Bearer {token}"}
        async with httpx2.AsyncClient(trust_env=False, timeout=5) as client:
            reply = await client.post(self.endpoint, json=request, headers=headers)
            self.assertEqual(reply.status_code, 200)
            headers["mcp-session-id"] = reply.headers["mcp-session-id"]
            headers["mcp-protocol-version"] = "2025-11-25"
            denied = await client.post(self.endpoint, headers=headers, json={
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "documents_index", "arguments": {}},
            })
            self.assertIn("permission_denied", denied.text)
            await client.delete(self.endpoint, headers=headers)
            reply = await client.post(self.endpoint, json=request,
                                      headers={key: value for key, value in headers.items()
                                               if key != "mcp-session-id"})
            self.assertEqual(reply.status_code, 200)
            headers["mcp-session-id"] = reply.headers["mcp-session-id"]
            mcp_auth.revoke_token(token)
            response = await client.get(self.endpoint, headers=headers)
            self.assertEqual(response.status_code, 401)

    async def test_invalid_port_connection_failure_and_deadline(self):
        with self.assertRaises(ValueError):
            async with mcp_client.create_http_client("https://remote.invalid"):
                self.fail("Destination arbitraire acceptée")
        with socket_loopback() as closed:
            with self.assertRaises(Exception) as caught:
                await mcp_client.inspect_server(timeout=4, http_port=closed.getsockname()[1])
            self.assertTrue(isinstance(caught.exception, (httpx2.ConnectError, ExceptionGroup)))
        with self.assertRaises(TimeoutError):
            await mcp_client.inspect_server(timeout=0, http_port=self.port)
        with running_http_server(self.root, self.scope) as (port, _):
            self.assertEqual((await mcp_client.inspect_server(http_port=port))["server"]["name"],
                             "MaintiDoc_SAN")
        with socket.socket() as closed:
            closed.settimeout(2)
            self.assertNotEqual(closed.connect_ex(("127.0.0.1", port)), 0)
