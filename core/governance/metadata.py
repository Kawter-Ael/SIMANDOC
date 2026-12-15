
"""Stockage persistant des métadonnées de gouvernance."""

import os
import sqlite3

from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone

from core.security.audit import audit_event, safe_identifier
from core.security.authorization import require_permission

from .policy import validate_classification


# Emplacement de la base SQLite.

DB_PATH = Path(
    os.getenv(
        "MAINTIDOC_GOVERNANCE_DB",
        str(Path(__file__).resolve().parents[2] / 'private' / 'governance.db')
    )
)


# 1. Obtenir la date actuelle en UTC.

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


# 2. Initialiser la base de gouvernance.

def initialize_database():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with closing(sqlite3.connect(DB_PATH)) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_governance (

                document_id TEXT PRIMARY KEY,

                classification TEXT NOT NULL
                    CHECK(
                        classification IN (
                            'public',
                            'internal',
                            'confidential'
                        )
                    ),

                owner_id INTEGER NOT NULL,

                retention_days INTEGER NOT NULL
                    CHECK(retention_days > 0),

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                updated_by INTEGER NOT NULL
            )
        """)

        connection.commit()


# 3. Créer ou modifier les métadonnées.

def set_document_metadata(
    user,
    document_id,
    classification,
    owner_id,
    retention_days=365,
):

    # Seul un utilisateur disposant des droits
    # d'administration documentaire peut modifier
    # les métadonnées.

    require_permission(user, "documents:index")

    if document_id is None:
        raise ValueError("Identifiant documentaire invalide.")
    safe_identifier(document_id)

    if type(owner_id) is not int or owner_id <= 0:
        raise ValueError("Responsable invalide.")

    if type(user.get("id")) is not int or user["id"] <= 0:
        raise ValueError("Administrateur invalide.")

    if (
        type(retention_days) is not int
        or not 1 <= retention_days <= 3650
    ):
        raise ValueError("Duree de conservation invalide.")

    classification = validate_classification(
        classification
    ).value

    initialize_database()

    with closing(sqlite3.connect(DB_PATH)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN IMMEDIATE")
        previous = connection.execute(
            "SELECT * FROM document_governance WHERE document_id = ?", (document_id,)
        ).fetchone()
        now = utc_now()
        connection.execute(
            """
            INSERT INTO document_governance (
                document_id,
                classification,
                owner_id,
                retention_days,
                created_at,
                updated_at,
                updated_by
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(document_id)
            DO UPDATE SET
                classification = excluded.classification,
                owner_id = excluded.owner_id,
                retention_days = excluded.retention_days,
                updated_at = excluded.updated_at,
                updated_by = excluded.updated_by
            """,
            (
                document_id,
                classification,
                owner_id,
                retention_days,
                now,
                now,
                user["id"],
            )
        )

        record = dict(connection.execute(
            "SELECT * FROM document_governance WHERE document_id = ?", (document_id,)
        ).fetchone())

    for field, event in (
        ("classification", "classification_changed"),
        ("owner_id", "owner_changed"),
        ("retention_days", "retention_changed"),
    ):
        if previous is None or previous[field] != record[field]:
            audit_event(event, "success", user=user, document_id=document_id)
    return record


# 4. Récupérer les métadonnées d'un document.
# Fonction interne à utiliser avec les contrôles
# d'accès de l'application.

def get_document_metadata(document_id):

    initialize_database()

    with closing(sqlite3.connect(DB_PATH)) as connection:

        connection.row_factory = sqlite3.Row

        record = connection.execute(
            """
            SELECT *
            FROM document_governance
            WHERE document_id = ?
            """,
            (document_id,)
        ).fetchone()

    if record is None:
        return None

    return dict(record)


# 5. Consulter toutes les métadonnées.
# Réservé à l'administration.

def list_document_metadata(user):

    require_permission(user, "documents:index")

    initialize_database()

    with closing(sqlite3.connect(DB_PATH)) as connection:

        connection.row_factory = sqlite3.Row

        records = connection.execute(
            """
            SELECT *
            FROM document_governance
            ORDER BY created_at DESC
            """
        ).fetchall()

    return [dict(record) for record in records]


# 6. Associer un document à ses métadonnées.

def enrich_document(document):

    metadata = get_document_metadata(
        document["document_id"]
    )

    # Un document sans métadonnées reste non classifié.

    return {
        **document,
        "classification": (
            metadata["classification"]
            if metadata else None
        ),
        "governance": metadata,
    }
