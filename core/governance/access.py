
"""Contrôle centralisé des accès documentaires."""

from .metadata import enrich_document

from .policy import (
    GovernanceError,
    require_document_access,
)

from .retention import retention_status

from core.security.audit import audit_event


def check_document_access(user, document, *, log_denial=True):
    """Vérifier la gouvernance avant un accès documentaire."""

    enriched = enrich_document(document)

    document_id = enriched["document_id"]

    try:

        # 1. Vérifier la classification et le rôle.

        require_document_access(
            user,
            enriched
        )

        # 2. Vérifier les métadonnées.

        metadata = enriched["governance"]

        if metadata is None:

            raise GovernanceError(
                "Document non classifie."
            )

        # 3. Vérifier la durée de conservation.

        retention = retention_status(metadata)

        if retention["status"] == "expired":

            raise GovernanceError(
                "Document expire."
            )

    except GovernanceError:

        if log_denial:
            audit_event("access_denied", "denied", user=user, document_id=document_id)

        raise

    # 4. Retourner le document autorisé.

    return enriched


def get_authorized_documents(user, documents):
    """Filtrer les documents accessibles à l'utilisateur."""

    authorized = []

    for document in documents:

        try:
            authorized.append(check_document_access(user, document, log_denial=False))
        except GovernanceError:
            continue

    return authorized


def verify_document_policy(user, document, expected):
    """Revérifier l’accès et écarter le résultat si la politique a changé."""
    current = check_document_access(user, document)
    if current["governance"] != expected:
        audit_event("access_denied", "denied", user=user, document_id=document["document_id"])
        raise GovernanceError("La politique documentaire a changé.")
    return current


def guarded_registry(registry, verify):
    """Contrôler chaque appel du registre avant la recherche, l’OCR ou la génération."""
    from functools import wraps

    def guard(function):
        """Préserver la signature de l’outil lors de l’ajout du contrôle."""
        @wraps(function)
        def invoke(**arguments):
            """Revérifier l’accès à chaque invocation."""
            verify()
            return function(**arguments)
        return invoke

    return {name: tool.model_copy(update={"func": guard(tool.func)})
            for name, tool in registry.items()}
