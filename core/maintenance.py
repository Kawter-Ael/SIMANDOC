"""Registre privé des tickets SAN. Aucun historique fictif ni accès intercompte."""
from contextlib import closing, contextmanager
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4
from core.security.authorization import has_permission
from core.security.authentication import accounts

DRAFT_TTL = 600

class MaintenanceError(Exception):
    pass


def _actor(user, permission):
    if not user or not has_permission(user, permission):
        raise MaintenanceError('permission_denied')
    current = accounts(user.get('username')) if user.get('username') else []
    if not current or current[0]['role'] != user['role'] or not has_permission(current[0], permission):
        raise MaintenanceError('permission_denied')
    return current[0]['username']


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', value):
        raise MaintenanceError('invalid_identifier')
    return value


def _description(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 1000 or any(ord(c) < 32 and c not in '\n\t' for c in value):
        raise MaintenanceError('invalid_description')
    return value.strip()


@contextmanager
def _db():
    default = Path(os.getenv('MAINTIDOC_GOVERNANCE_DB') or Path(__file__).resolve().parents[1] / 'private' / 'governance.db').parent / 'maintenance.sqlite3'
    path = Path(os.getenv('MAINTIDOC_MAINTENANCE_DB') or default)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript('''CREATE TABLE IF NOT EXISTS drafts (
          draft_id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_id TEXT NOT NULL,
          equipment_id TEXT NOT NULL, description TEXT NOT NULL, expires_at INTEGER NOT NULL,
          state TEXT NOT NULL CHECK(state IN ('pending','approved','refused','created')),
          UNIQUE(owner, request_id));
          CREATE TABLE IF NOT EXISTS tickets (
          ticket_id TEXT PRIMARY KEY, draft_id TEXT NOT NULL UNIQUE,
          owner TEXT NOT NULL, equipment_id TEXT NOT NULL, description TEXT NOT NULL,
          created_at INTEGER NOT NULL, status TEXT NOT NULL CHECK(status IN ('open','closed')));
          CREATE TABLE IF NOT EXISTS maintenance_events (
          event_id INTEGER PRIMARY KEY, owner TEXT NOT NULL, draft_id TEXT NOT NULL,
          action TEXT NOT NULL, occurred_at INTEGER NOT NULL);''')
        with conn:
            conn.execute('BEGIN IMMEDIATE')
            yield conn


def _event(db, owner, draft, action):
    db.execute('INSERT INTO maintenance_events(owner,draft_id,action,occurred_at) VALUES (?,?,?,?)',
               (owner, draft, action, int(time.time())))


def _draft(db, owner, draft_id):
    row = db.execute('SELECT * FROM drafts WHERE owner=? AND draft_id=?', (owner, _identifier(draft_id))).fetchone()
    if row is None:
        raise MaintenanceError('draft_not_found')
    return row


def _public_draft(row):
    return {k: row[k] for k in ('draft_id','equipment_id','description','expires_at','state')}


def prepare_ticket(user, equipment_id, description, request_id):
    owner = _actor(user, 'maintenance:create')
    equipment_id, description, request_id = _identifier(equipment_id), _description(description), _identifier(request_id)
    with _db() as db:
        row = db.execute('SELECT * FROM drafts WHERE owner=? AND request_id=?', (owner, request_id)).fetchone()
        if row:
            if (row['equipment_id'], row['description']) != (equipment_id, description):
                raise MaintenanceError('idempotency_conflict')
            return _public_draft(row)
        draft = uuid4().hex
        db.execute('INSERT INTO drafts VALUES (?,?,?,?,?,?,?)', (draft, owner, request_id, equipment_id, description, int(time.time())+DRAFT_TTL, 'pending'))
        _event(db, owner, draft, 'prepared')
        return _public_draft(_draft(db, owner, draft))


def decide_ticket(user, draft_id, equipment_id, description, approved):
    """Appelé uniquement par une interaction humaine authentifiée, jamais exposé MCP."""
    owner = _actor(user, 'maintenance:create')
    if type(approved) is not bool:
        raise MaintenanceError('invalid_decision')
    with _db() as db:
        row = _draft(db, owner, draft_id)
        if (row['equipment_id'], row['description']) != (_identifier(equipment_id), _description(description)):
            raise MaintenanceError('draft_changed')
        if row['state'] != 'pending' or row['expires_at'] <= int(time.time()):
            raise MaintenanceError('draft_not_pending_or_expired')
        state = 'approved' if approved else 'refused'
        db.execute('UPDATE drafts SET state=? WHERE draft_id=?', (state, draft_id))
        _event(db, owner, draft_id, state)
        return state


def create_ticket(user, draft_id):
    owner = _actor(user, 'maintenance:create')
    with _db() as db:
        row = _draft(db, owner, draft_id)
        if row['state'] == 'created':
            return dict(db.execute('SELECT ticket_id,equipment_id,status,created_at FROM tickets WHERE draft_id=?', (draft_id,)).fetchone())
        if row['state'] != 'approved' or row['expires_at'] <= int(time.time()):
            raise MaintenanceError('human_approval_required')
        ticket = 'INC-' + uuid4().hex
        now = int(time.time())
        db.execute('INSERT INTO tickets VALUES (?,?,?,?,?,?,?)', (ticket, draft_id, owner, row['equipment_id'], row['description'], now, 'open'))
        db.execute("UPDATE drafts SET state='created' WHERE draft_id=?", (draft_id,))
        _event(db, owner, draft_id, 'created')
        return dict(ticket_id=ticket,equipment_id=row['equipment_id'],status='open',created_at=now)


def _tickets(user, equipment_id, open_only):
    owner = _actor(user, 'maintenance:read')
    equipment_id = _identifier(equipment_id)
    with _db() as db:
        sql = 'SELECT ticket_id,equipment_id,description,status,created_at FROM tickets WHERE owner=? AND equipment_id=?'
        if open_only:
            sql += " AND status='open'"
        rows = db.execute(sql+' ORDER BY created_at DESC,ticket_id LIMIT 50', (owner,equipment_id)).fetchall()
        return {'equipment_id': equipment_id, 'items':[dict(row) for row in rows], 'limit':50}


def get_equipment_history(user, equipment_id):
    return _tickets(user, equipment_id, False)


def get_open_tickets(user, equipment_id):
    return _tickets(user, equipment_id, True)
