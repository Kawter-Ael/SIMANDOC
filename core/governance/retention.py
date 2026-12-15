
"""Gestion du cycle de vie des documents."""

from datetime import datetime, timedelta, timezone

from .metadata import list_document_metadata


# Alerte 30 jours avant expiration.

WARNING_DAYS = 30


def expiration_date(metadata):
    """Calculer la date d'expiration."""

    created_at = datetime.fromisoformat(
        metadata["created_at"]
    )

    if created_at.tzinfo is None:
        raise ValueError("Date sans fuseau horaire.")

    retention_days = metadata["retention_days"]

    if (
        type(retention_days) is not int
        or not 1 <= retention_days <= 3650
    ):
        raise ValueError("Duree de conservation invalide.")

    return created_at + timedelta(
        days=retention_days
    )


def retention_status(metadata, now=None):
    """Determiner le statut de conservation."""

    if now is None:
        now = datetime.now(timezone.utc)

    if now.tzinfo is None:
        raise ValueError("Date sans fuseau horaire.")

    expires_at = expiration_date(metadata)

    remaining = expires_at - now

    if remaining.total_seconds() <= 0:

        status = "expired"

    elif remaining <= timedelta(days=WARNING_DAYS):

        status = "expiring_soon"

    else:

        status = "active"

    return {
        "document_id": metadata["document_id"],
        "classification": metadata["classification"],
        "expires_at": expires_at.isoformat(),
        "remaining_days": remaining.days,
        "status": status,
    }


def retention_report(user):
    """Generer le rapport de conservation."""

    documents = list_document_metadata(user)

    now = datetime.now(timezone.utc)

    results = [
        retention_status(document, now)
        for document in documents
    ]

    return {
        "total": len(results),

        "active": [
            item for item in results
            if item["status"] == "active"
        ],

        "expiring_soon": [
            item for item in results
            if item["status"] == "expiring_soon"
        ],

        "expired": [
            item for item in results
            if item["status"] == "expired"
        ],
    }


def get_expired_documents(user):
    """Lister les documents expires."""

    report = retention_report(user)

    return report["expired"]
