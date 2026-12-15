
from core.governance import (
    can_access_document,
    require_document_access,
    filter_authorized_documents,
    GovernanceError,
)


admin = {
    "id": 1,
    "role": "admin",
}

technicien = {
    "id": 2,
    "role": "technicien",
}


documents = [

    {
        "document_id": "doc-001",
        "classification": "public",
    },

    {
        "document_id": "doc-002",
        "classification": "internal",
    },

    {
        "document_id": "doc-003",
        "classification": "confidential",
    },

    {
        "document_id": "doc-004",
    },
]


assert can_access_document(admin, documents[2])

print("[OK] Admin : document confidentiel autorise")


assert not can_access_document(
    technicien, documents[2]
)

print("[OK] Technicien : document confidentiel refuse")


assert can_access_document(
    technicien, documents[1]
)

print("[OK] Technicien : document interne autorise")


assert not can_access_document(
    None, documents[0]
)

print("[OK] Utilisateur non authentifie refuse")


assert not can_access_document(
    admin, documents[3]
)

print("[OK] Document non classifie refuse")


authorized = filter_authorized_documents(
    technicien,
    documents
)

assert len(authorized) == 2

print("[OK] Filtrage documentaire")


try:

    require_document_access(
        technicien,
        documents[2]
    )

except GovernanceError:

    print("[OK] Acces interdit bloque")

else:

    raise AssertionError(
        "Acces interdit accepte."
    )


print("Tous les tests sont valides.")
