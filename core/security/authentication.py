"""Local account storage for the user creation script."""

import os
from hashlib import sha256
import sqlite3
from contextlib import closing
from pathlib import Path


def _database_path() -> Path:
    default = Path(__file__).resolve().parents[2] / "data" / "users.sqlite3"
    return Path(os.environ.get("MAINTIDOC_USERS_DB") or default)


def authenticate(username: str, password: str) -> dict | None:
    from argon2 import PasswordHasher
    from argon2.exceptions import VerificationError, InvalidHashError

    path = _database_path()
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        user = database.execute(
            "SELECT username, role, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    if user is None:
        return None
    try:
        PasswordHasher().verify(user[2], password)
    except (VerificationError, InvalidHashError):
        return None
    return {"username": user[0], "role": user[1]}


def create_user(username: str, password: str, role: str) -> None:
    """Store a new account with an Argon2id password hash."""
    username = username.strip()
    if not username:
        raise ValueError("L'identifiant est obligatoire.")
    if role not in {"admin", "technicien"}:
        raise ValueError("Le rôle doit être admin ou technicien.")
    if not password.strip():
        raise ValueError("Le mot de passe est obligatoire.")

    from argon2 import PasswordHasher

    path = _database_path()
    password_hash = PasswordHasher().hash(password)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as database, database:
        database.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('admin', 'technicien'))
            )
            """
        )
        created = database.execute(
            """
            INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)
            ON CONFLICT(username) DO NOTHING
            """,
            (username, password_hash, role),
        )
        if created.rowcount == 0:
            raise ValueError("Cet identifiant existe déjà.")


def accounts(username=None):
    """Lire les identités sans charger les empreintes de mots de passe."""
    path = _database_path().resolve()
    if not path.is_file():
        return []
    query = "SELECT username, role FROM users"
    args = ()
    if username is not None:
        query += " WHERE username = ?"
        args = (username,)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        rows = database.execute(query + " ORDER BY username", args).fetchall()
    return [{"id": account_id(name), "username": name, "role": role} for name, role in rows]


def account_id(username):
    """Identifier les comptes existants sans modifier leur schéma SQLite."""
    return (int.from_bytes(sha256(username.encode("utf-8")).digest()[:8], "big") >> 1) or 1
