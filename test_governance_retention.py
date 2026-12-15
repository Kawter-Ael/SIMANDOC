
"""Tests de la politique de conservation."""

from datetime import datetime, timedelta, timezone

from core.governance.retention import (
    expiration_date,
    retention_status,
)


now = datetime.now(timezone.utc)


def create_document(document_id, age, retention):

    return {
        "document_id": document_id,

        "classification": "internal",

        "created_at": (
            now - timedelta(days=age)
        ).isoformat(),

        "retention_days": retention,
    }


# Test 1 : Document actif.

active = create_document(
    "doc-001", 100, 365
)

assert retention_status(
    active, now
)["status"] == "active"

print("[OK] Document actif")


# Test 2 : Expiration proche.

expiring = create_document(
    "doc-002", 350, 365
)

assert retention_status(
    expiring, now
)["status"] == "expiring_soon"

print("[OK] Expiration proche detectee")


# Test 3 : Document expire.

expired = create_document(
    "doc-003", 400, 365
)

assert retention_status(
    expired, now
)["status"] == "expired"

print("[OK] Document expire detecte")


# Test 4 : Calcul de la date.

expected = datetime.fromisoformat(
    active["created_at"]
) + timedelta(days=365)

assert expiration_date(active) == expected

print("[OK] Date expiration correcte")


# Test 5 : Date exacte d'expiration.

boundary = create_document(
    "doc-004", 365, 365
)

assert retention_status(
    boundary, now
)["status"] == "expired"

print("[OK] Limite expiration correcte")


# Test 6 : Duree invalide.

invalid = create_document(
    "doc-005", 100, -1
)

try:

    expiration_date(invalid)

except ValueError:

    print("[OK] Duree invalide refusee")

else:

    raise AssertionError(
        "Duree invalide acceptee."
    )


print("Tous les tests sont valides.")

