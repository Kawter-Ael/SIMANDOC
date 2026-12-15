"""Short-lived, single-use Telegram pairing codes shared with Streamlit."""
import hashlib
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

CODE_SECONDS = 300
SESSION_SECONDS = 1800
ATTEMPT_WINDOW = 300
MAX_ATTEMPTS = 5


@contextmanager
def database():
    root = Path(os.getenv('MAINTIDOC_TELEGRAM_AUTH_DIR') or Path(__file__).resolve().parents[2] / 'private')
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / 'telegram-auth.sqlite3', timeout=10, isolation_level=None)
    try:
        if os.name != 'nt':
            os.chmod(root / 'telegram-auth.sqlite3', 0o600)
        db.execute('CREATE TABLE IF NOT EXISTS codes (digest TEXT PRIMARY KEY, username TEXT NOT NULL, expires REAL NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS attempts (uid INTEGER NOT NULL, stamp REAL NOT NULL)')
        yield db
    finally:
        db.close()


def issue(username, now=None):
    now = time.time() if now is None else now
    code = secrets.token_urlsafe(18)
    digest = hashlib.sha256(code.encode('ascii')).hexdigest()
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('DELETE FROM codes WHERE expires <= ? OR username = ?', (now, username))
        db.execute('INSERT INTO codes VALUES (?, ?, ?)', (digest, username, now + CODE_SECONDS))
        db.commit()
    return code


def consume(uid, code, now=None):
    now = time.time() if now is None else now
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('DELETE FROM attempts WHERE stamp <= ?', (now - ATTEMPT_WINDOW,))
        count = db.execute('SELECT COUNT(*) FROM attempts WHERE uid = ?', (uid,)).fetchone()[0]
        if count >= MAX_ATTEMPTS:
            db.commit()
            return None, 'limited'
        db.execute('INSERT INTO attempts VALUES (?, ?)', (uid, now))
        digest = hashlib.sha256(code.encode('utf-8')).hexdigest()
        row = db.execute('SELECT username, expires FROM codes WHERE digest = ?', (digest,)).fetchone()
        db.execute('DELETE FROM codes WHERE digest = ? OR expires <= ?', (digest, now))
        if row and row[1] > now:
            db.execute('DELETE FROM attempts WHERE uid = ?', (uid,))
            db.commit()
            return row[0], 'ok'
        db.commit()
        return None, 'invalid'
