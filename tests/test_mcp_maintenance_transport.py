"""End-to-end maintenance authorization over a real local MCP HTTP server."""
import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx2
from mcp import MCPError
from core import maintenance, mcp_client
from core.security.authentication import accounts, create_user
from core.security.mcp_auth import create_token
from core.security import audit


class MaintenanceTransportTests(unittest.TestCase):
    def test_authenticated_ticket_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(os.environ, MAINTIDOC_USERS_DB=str(root / 'users.db'),
                       MAINTIDOC_GOVERNANCE_DB=str(root / 'governance.db'),
                       MAINTIDOC_MAINTENANCE_DB=str(root / 'maintenance.db'),
                       MAINTIDOC_AUDIT_PATH=str(root / 'audit.jsonl'))
            with (patch.dict(os.environ, env, clear=True),
                  patch.object(audit, 'AUDIT_PATH', root / 'audit.jsonl')):
                create_user('alice', 'isolated-test-password', 'technicien')
                create_user('bob', 'isolated-test-password', 'technicien')
                service = create_token('alice')
                personal = create_token('alice', maintenance=True)
                other = create_token('bob', maintenance=True)
                principal = accounts('alice')[0]
                with socket.socket() as s:
                    s.bind(('127.0.0.1', 0))
                    port = s.getsockname()[1]
                proc = subprocess.Popen([sys.executable, '-m', 'core.mcp_server',
                    '--transport', 'streamable-http', '--http-port', str(port), '--maintenance'],
                    env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.addCleanup(lambda: proc.poll() is None and proc.kill())
                url = f'http://127.0.0.1:{port}/mcp'
                try:
                    deadline = time.monotonic() + 40
                    while time.monotonic() < deadline:
                        if proc.poll() is not None:
                            self.fail('MCP server exited during startup')
                        try:
                            with socket.create_connection(('127.0.0.1', port), timeout=0.5):
                                break
                        except OSError:
                            time.sleep(0.1)
                    else:
                        self.fail('MCP server startup timed out')

                    async def exercise():
                        async with httpx2.AsyncClient(trust_env=False) as http:
                            response = await http.post(url, json={})
                            self.assertEqual(response.status_code, 401)
                        async with mcp_client._http_session(url, token=service) as client:
                            with self.assertRaisesRegex(MCPError, 'permission_denied'):
                                await client.call_tool('get_open_tickets', {'request': {'equipment_id': 'SAN-TEST'}})
                        async with mcp_client._http_session(url, token=personal) as client:
                            names = {t.name for t in (await client.list_tools()).tools}
                            self.assertTrue({'prepare_ticket', 'create_ticket', 'get_open_tickets', 'get_equipment_history'} <= names)
                            result = await client.call_tool('prepare_ticket', {'request': {
                                'equipment_id': 'SAN-TEST', 'description': 'Port hors service', 'request_id': 'req-1'}})
                            self.assertFalse(result.is_error)
                            draft = result.structured_content
                            args = {'request': {'draft_id': draft['draft_id']}}
                            self.assertTrue((await client.call_tool('create_ticket', args)).is_error)
                            maintenance.decide_ticket(principal, draft['draft_id'], draft['equipment_id'], draft['description'], True)
                            first = await client.call_tool('create_ticket', args)
                            self.assertFalse(first.is_error)
                            second = await client.call_tool('create_ticket', args)
                            self.assertEqual(first.structured_content, second.structured_content)
                            history = await client.call_tool('get_equipment_history', {'request': {'equipment_id': 'SAN-TEST'}})
                            self.assertEqual(len(history.structured_content['items']), 1)
                            opened = await client.call_tool('get_open_tickets', {'request': {'equipment_id': 'SAN-TEST'}})
                            self.assertEqual(opened.structured_content['items'], history.structured_content['items'])
                        async with mcp_client._http_session(url, token=other) as client:
                            history = await client.call_tool('get_equipment_history', {'request': {'equipment_id': 'SAN-TEST'}})
                            self.assertEqual(history.structured_content['items'], [])
                            self.assertTrue((await client.call_tool('create_ticket', args)).is_error)
                    asyncio.run(exercise())
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
