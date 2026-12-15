from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from core import maintenance as m
from core.security.authentication import create_user, accounts
from core.security.mcp_auth import create_token, hash_token, is_maintenance_token_hash, authenticate_token, revoke_token

class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {'MAINTIDOC_USERS_DB':str(root/'users.db'),'MAINTIDOC_MAINTENANCE_DB':str(root/'maintenance.db')})
        self.env.start(); self.addCleanup(self.env.stop)
        self.audit = patch('core.security.audit.AUDIT_PATH',root/'audit.jsonl')
        self.audit.start(); self.addCleanup(self.audit.stop)
        create_user('alice','test-only-password','technicien')
        create_user('bob','test-only-password','admin')
        self.a,self.b = accounts('alice')[0],accounts('bob')[0]

    def draft(self):
        return m.prepare_ticket(self.a,'SAN-SW-01','Port indisponible','request-1')

    def approve(self,d):
        return m.decide_ticket(self.a,d['draft_id'],d['equipment_id'],d['description'],True)

    def test_no_approval_no_ticket(self):
        d = self.draft()
        with self.assertRaisesRegex(m.MaintenanceError,'human_approval_required'): m.create_ticket(self.a,d['draft_id'])
        self.assertEqual(m.get_open_tickets(self.a,'SAN-SW-01')['items'],[])

    def test_exact_draft_and_replay_concurrent(self):
        d = self.draft()
        self.assertEqual(self.draft(),d)
        with self.assertRaisesRegex(m.MaintenanceError,'idempotency_conflict'): m.prepare_ticket(self.a,'SAN-SW-01','autre','request-1')
        with self.assertRaisesRegex(m.MaintenanceError,'draft_changed'): m.decide_ticket(self.a,d['draft_id'],d['equipment_id'],'autre',True)
        self.approve(d)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _:m.create_ticket(self.a,d['draft_id']),range(2)))
        self.assertEqual(results[0],results[1])
        self.assertEqual(len(m.get_equipment_history(self.a,'SAN-SW-01')['items']),1)
        with closing(sqlite3.connect(os.environ['MAINTIDOC_MAINTENANCE_DB'])) as db, db:
            self.assertEqual([x[0] for x in db.execute('SELECT action FROM maintenance_events ORDER BY event_id')],['prepared','approved','created'])

    def test_cross_account_and_no_history(self):
        d=self.draft()
        with self.assertRaisesRegex(m.MaintenanceError,'draft_not_found'): m.decide_ticket(self.b,d['draft_id'],d['equipment_id'],d['description'],True)
        self.approve(d);m.create_ticket(self.a,d['draft_id'])
        self.assertEqual(m.get_equipment_history(self.b,'SAN-SW-01')['items'],[])
        with self.assertRaisesRegex(m.MaintenanceError,'draft_not_found'): m.create_ticket(self.b,d['draft_id'])

    def test_refusal(self):
        d=self.draft();m.decide_ticket(self.a,d['draft_id'],d['equipment_id'],d['description'],False)
        with self.assertRaisesRegex(m.MaintenanceError,'human_approval_required'): m.create_ticket(self.a,d['draft_id'])
        with self.assertRaisesRegex(m.MaintenanceError,'draft_not_pending'): self.approve(d)

    def test_expired(self):
        d=self.draft()
        with patch('core.maintenance.time.time',return_value=d['expires_at']):
            with self.assertRaisesRegex(m.MaintenanceError,'draft_not_pending'): self.approve(d)
        self.approve(d)
        with patch('core.maintenance.time.time',return_value=d['expires_at']):
            with self.assertRaisesRegex(m.MaintenanceError,'human_approval_required'): m.create_ticket(self.a,d['draft_id'])

    def test_invalid_and_unauthenticated(self):
        with self.assertRaisesRegex(m.MaintenanceError,'permission_denied'): m.get_open_tickets(None,'SAN-SW-01')
        with self.assertRaisesRegex(m.MaintenanceError,'invalid_identifier'): m.prepare_ticket(self.a,'../bad','ok','id')
        with self.assertRaisesRegex(m.MaintenanceError,'invalid_description'): m.prepare_ticket(self.a,'SAN',' ','id')

    def test_personal_token_distinguished(self):
        service=create_token('alice'); personal=create_token('alice',maintenance=True)
        self.assertFalse(is_maintenance_token_hash(hash_token(service)))
        self.assertTrue(is_maintenance_token_hash(hash_token(personal)))
        self.assertEqual(authenticate_token(personal)['username'],'alice')
        revoke_token(personal); self.assertIsNone(authenticate_token(personal))

if __name__=='__main__': unittest.main()
