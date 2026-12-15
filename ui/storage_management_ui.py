"""Local storage status and read-only collection inspection in Streamlit."""
from datetime import datetime, timezone
import hashlib

import pandas as pd
import streamlit as st

from managed_storage import get_local_storage, collection_summary, inspect_points, safe_error
from storage_config import qdrant_server_url
from vector_store import COLLECTIONS
from core.governance import get_authorized_documents
from core.governance.access import verify_document_policy
from ui.auth_ui import current_user, require_permission


def render_local_storage():
    server_url = qdrant_server_url()
    try:
        with st.spinner('Ouverture du stockage Qdrant…' if server_url else 'Ouverture du stockage local…'):
            store = get_local_storage()
    except Exception as error:
        if server_url:
            st.error(f'Ouverture du stockage Qdrant serveur impossible ({server_url}) · {type(error).__name__}: {error}')
            st.stop()
        st.error(safe_error(error))
        st.info('Fermez les autres applications utilisant ce dossier et conservez les fichiers de verrouillage Qdrant.')
        st.stop()
    scope = hashlib.sha256(f'local-persistent:{store.root}:{store.server_url or store.vector_path}'.encode()).hexdigest()[:16]
    if st.session_state.get('_local_storage_scope') != scope:
        for key in ('search', 'answer', 'index_attempt', 'point_cursor', 'storage_summary'):
            st.session_state.pop(key, None)
        st.session_state['_local_storage_scope'] = scope
    return store, scope


def render_storage_dashboard(store, scope):
    require_permission('diagnostics:run')
    st.title('Collections Qdrant' if store.server_url else 'Collections Qdrant Local')
    docs = get_authorized_documents(current_user(), store.documents())
    revision = sorted(d['generation'] for d in docs)
    refresh = st.button('Vérifier le stockage', key='verify_storage')
    saved = st.session_state.get('storage_summary')
    if refresh or not saved or saved['scope'] != scope or saved['revision'] != revision:
        require_permission('diagnostics:run')
        try:
            rows = collection_summary(store)
            saved = {'scope': scope, 'revision': revision, 'rows': rows,
                     'checked': datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}
            st.session_state['storage_summary'] = saved
        except Exception as error:
            st.session_state.pop('storage_summary', None)
            st.error(safe_error(error))
            return
    mode = 'serveur' if store.server_url else 'local'
    st.success(f'Stockage {mode} accessible · dernier contrôle {saved["checked"]}')
    count, documents = st.columns(2)
    count.metric('Collections', sum(row['État'] == 'Accessible' for row in saved['rows']))
    documents.metric('Documents indexés', len(docs))
    if store.recovery_warnings:
        st.warning('Une opération de nettoyage est différée. Vérifiez le stockage avant de réessayer.')
    st.dataframe(pd.DataFrame(saved['rows']), hide_index=True)
    st.caption('Le nombre de points décrit les collections ; seules les générations actives du catalogue sont recherchées.')
    if not st.checkbox('Consulter les métadonnées des points', key='show_points_' + scope):
        return
    collection = st.selectbox('Collection à consulter', list(COLLECTIONS.values()), key='point_collection_' + scope)
    show_vectors = st.checkbox('Afficher aussi les vecteurs complets', key='show_vectors_' + scope)
    cursor_key = (scope, collection, show_vectors, tuple(revision))
    cursor = st.session_state.get('point_cursor', {})
    if cursor.get('key') != cursor_key:
        cursor = {'key': cursor_key, 'offset': None}
        st.session_state['point_cursor'] = cursor
    require_permission('diagnostics:run')
    try:
        for doc in docs:
            verify_document_policy(current_user(), doc, doc['governance'])
        points, next_offset = inspect_points(store, collection, show_vectors, cursor['offset'],
                                            generations=set(revision))
        for doc in docs:
            verify_document_policy(current_user(), doc, doc['governance'])
        st.caption('Lecture seule · 20 points maximum par page · documents actifs de ce catalogue uniquement')
        st.json(points, expanded=False)
        left, right = st.columns(2)
        if left.button('Première page', key='points_first'):
            st.session_state['point_cursor'] = {'key': cursor_key, 'offset': None}
            st.rerun()
        if right.button('Page suivante', key='points_next', disabled=next_offset is None):
            st.session_state['point_cursor'] = {'key': cursor_key, 'offset': next_offset}
            st.rerun()
    except Exception as error:
        st.error(safe_error(error))
