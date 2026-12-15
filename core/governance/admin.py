"""Révision administrative des métadonnées du catalogue actif."""

from core.security.authentication import accounts
from core.security.authorization import require_permission

from .metadata import set_document_metadata


def update_catalog_metadata(user, store, document_id, generation, classification, owner_id, retention_days):
    """Valider le document actif et le compte responsable avant la mise à jour."""
    require_permission(user, "documents:index")
    actor = accounts(user.get("username"))
    if len(actor) != 1 or actor[0] != user:
        raise PermissionError("Compte administrateur indisponible.")
    with store.snapshot():
        document = next((item for item in store.documents()
                         if item["document_id"] == document_id and item["generation"] == generation), None)
        if document is None or not store.resolve(document["source_pdf"]).is_file():
            raise ValueError("Document source absent ou génération modifiée.")
        if sum(account["id"] == owner_id for account in accounts()) != 1:
            raise ValueError("Le responsable sélectionné est introuvable.")
        return set_document_metadata(user, document_id, classification, owner_id, retention_days)
