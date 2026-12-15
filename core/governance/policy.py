
"""Politique de gouvernance documentaire."""

from enum import Enum

from core.security.authorization import has_permission


class Classification(str, Enum):

    PUBLIC = "public"

    INTERNAL = "internal"

    CONFIDENTIAL = "confidential"


# Permissions selon la classification.

DOCUMENT_ACCESS = {

    Classification.PUBLIC: frozenset({
        "admin",
        "technicien",
    }),

    Classification.INTERNAL: frozenset({
        "admin",
        "technicien",
    }),

    Classification.CONFIDENTIAL: frozenset({
        "admin",
    }),
}


class GovernanceError(PermissionError):
    """Violation de la politique documentaire."""
    pass


def validate_classification(classification):
    """Vérifier la classification documentaire."""

    try:

        return Classification(classification)

    except (ValueError, TypeError):

        raise GovernanceError(
            "Classification documentaire invalide."
        ) from None


def can_access_document(user, document):
    """Vérifier le droit de consulter un document."""

    if not isinstance(user, dict):
        return False

    if not isinstance(document, dict):
        return False

    if not has_permission(user, "documents:read"):
        return False

    try:

        classification = validate_classification(
            document.get("classification")
        )

    except GovernanceError:

        return False

    allowed_roles = DOCUMENT_ACCESS.get(
        classification,
        frozenset()
    )

    return user.get("role") in allowed_roles


def require_document_access(user, document):
    """Bloquer les accès documentaires interdits."""

    if not can_access_document(user, document):

        raise GovernanceError(
            "Acces documentaire non autorise."
        )


def filter_authorized_documents(user, documents):
    """Retourner uniquement les documents autorisés."""

    return [
        document
        for document in documents
        if can_access_document(user, document)
    ]