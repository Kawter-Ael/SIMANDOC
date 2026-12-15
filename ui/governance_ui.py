"""Inventaire et révision des politiques documentaires dans Streamlit."""

import streamlit as st

from core.governance import Classification, enrich_document, retention_status
from core.governance.admin import update_catalog_metadata
from core.security.authentication import accounts
from ui.auth_ui import current_user, require_permission

STATUS = {"active": "Actif", "expiring_soon": "Expire bientôt", "expired": "Expiré",
          "unclassified": "Non classifié"}


def render_governance(store, scope):
    """Afficher le catalogue de migration et enregistrer les choix explicites."""
    require_permission("documents:index")
    st.title("Gouvernance documentaire")
    documents = {}
    people = {account["id"]: account["username"] for account in accounts()}
    rows = []
    for raw in store.documents():
        document = enrich_document(raw)
        metadata = document["governance"]
        retention = retention_status(metadata) if metadata else {"status": "unclassified"}
        document["retention"] = retention
        documents[document["document_id"]] = document
        rows.append({"Document": document["name"], "Statut": STATUS[retention["status"]],
                     "Classification": document["classification"],
                     "Responsable": people.get(metadata["owner_id"], "Compte introuvable") if metadata else None,
                     "Conservation (jours)": metadata["retention_days"] if metadata else None,
                     "Expiration (UTC)": retention.get("expires_at")})
    if not rows:
        st.info("Aucun document indexé.")
        return
    st.dataframe(rows, hide_index=True)
    view = st.selectbox("Statut à réviser", ["Tous", *STATUS.values()])
    candidates = [key for key, doc in documents.items()
                  if view == "Tous" or view == STATUS[doc["retention"]["status"]]]
    if not candidates:
        st.info("Aucun document avec ce statut.")
        return
    key = st.selectbox("Document à réviser", candidates,
                       format_func=lambda value: f"{documents[value]['name']} · {value[:16]}")
    doc = documents[key]
    metadata = doc["governance"] or {}
    values = [classification.value for classification in Classification]
    owners = list(people)
    form_key = f"{scope}:{doc['generation']}:{metadata.get('updated_at', '')}"
    with st.form(form_key):
        classification = st.selectbox("Classification", values,
                                      index=values.index(doc["classification"]) if metadata else None)
        owner = st.selectbox("Responsable", owners, format_func=people.get,
                             index=owners.index(metadata["owner_id"]) if metadata.get("owner_id") in people else None)
        days = st.number_input("Conservation (jours)", min_value=1, max_value=3650,
                               value=metadata.get("retention_days", 365))
        submitted = st.form_submit_button("Enregistrer la politique", type="primary")
    if submitted:
        require_permission("documents:index")
        try:
            update_catalog_metadata(current_user(), store, key, doc["generation"], classification, owner, days)
        except (ValueError, PermissionError) as error:
            st.error(str(error))
        else:
            st.session_state["governance_saved"] = True
            st.rerun()
    if st.session_state.pop("governance_saved", False):
        st.success("Politique enregistrée.")
