
"""Authentification des clients MCP."""

import secrets
import hashlib
import sqlite3
import time

from contextlib import closing

from .authentication import _database_path, account_id
from .audit import audit_event
from .authorization import has_permission


TOKEN_DURATION = 86400  # 24 heures


def initialize_tokens():
    """Créer la table des jetons dans la base des comptes existante."""
    database_uri = _database_path().resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS mcp_tokens (
                token_hash TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(username) REFERENCES users(username)
            )
        """)

        connection.commit()
    return database_uri


def hash_token(token):
    """Calculer l'empreinte du token."""

    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


def create_token(username, *, maintenance=False):
    """Générer un jeton pour un compte existant."""

    database_uri = initialize_tokens()

    token = secrets.token_urlsafe(32)

    token_hash = hash_token(token)

    now = int(time.time())

    expiration = now + TOKEN_DURATION

    with closing(sqlite3.connect(database_uri, uri=True)) as connection:

        connection.execute("PRAGMA foreign_keys = ON")

        user = connection.execute(
            """
            SELECT username FROM users
            WHERE username = ?
            """,
            (username,)
        ).fetchone()

        if user is None:
            raise ValueError("Utilisateur non autorisé.")

        connection.execute(
            """
            INSERT INTO mcp_tokens
                (token_hash, username,
                 created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (token_hash, username, now, expiration)
        )

        if maintenance:
            connection.execute("""CREATE TABLE IF NOT EXISTS maintenance_tokens (
                token_hash TEXT PRIMARY KEY REFERENCES mcp_tokens(token_hash))""")
            connection.execute("INSERT INTO maintenance_tokens VALUES (?)", (token_hash,))
        connection.commit()

    audit_event('token_created', 'success', user={'id': account_id(username)})
    return token


def authenticate_token(token):
    """Identifier le propriétaire d'un token valide."""

    if not isinstance(token, str):
        return None

    if not 32 <= len(token) <= 128:
        return None

    return authenticate_token_hash(hash_token(token))


def authenticate_token_hash(token_hash):
    """Relire la validité du jeton et le rôle courant sans conserver le secret brut."""
    path = _database_path().resolve()
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        if connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'mcp_tokens'"
        ).fetchone() is None:
            return None
        user = connection.execute(
            """
            SELECT u.username, u.role
            FROM mcp_tokens AS t
            JOIN users AS u ON t.username = u.username
            WHERE t.token_hash = ?
              AND t.active = 1
              AND t.expires_at > ?
            """,
            (
                token_hash,
                int(time.time())
            )
        ).fetchone()

    if user is None:
        return None

    return {
        "username": user[0],
        "role": user[1],
    }


def revoke_token(token):
    """Désactiver un token MCP."""

    database_uri = initialize_tokens()

    with closing(sqlite3.connect(database_uri, uri=True)) as connection:

        result = connection.execute(
            """
            UPDATE mcp_tokens
            SET active = 0
            WHERE token_hash = ? AND active = 1
            """,
            (hash_token(token),)
        )

        connection.commit()

        if result.rowcount:
            audit_event('token_revoked', 'success')
        return result.rowcount


def revoke_user_tokens(username):
    """Révoquer tous les jetons encore actifs d'un compte."""
    database_uri = initialize_tokens()
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        result = connection.execute(
            "UPDATE mcp_tokens SET active = 0 WHERE username = ? AND active = 1", (username,)
        )
        connection.commit()
        if result.rowcount:
            audit_event('token_revoked', 'success', user={'id': account_id(username)})
        return result.rowcount


def authorize_mcp(token, permission):
    """Authentifier puis vérifier les permissions."""

    user = authenticate_token(token)

    if user is None:
        raise PermissionError(
            "Authentification MCP refusée."
        )

    if not has_permission(user, permission):
        raise PermissionError("Permission MCP refusée.")

    return user


def is_maintenance_token_hash(token_hash):
    """Un jeton documentaire ne peut pas effectuer d'opérations métier."""
    if not token_hash:
        return False
    path = _database_path().resolve()
    if not path.is_file():
        return False
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_schema WHERE name='maintenance_tokens' AND type='table'").fetchone():
            return False
        return bool(connection.execute("SELECT 1 FROM maintenance_tokens WHERE token_hash=?", (token_hash,)).fetchone())
