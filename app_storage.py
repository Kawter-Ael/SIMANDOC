"""MaintiDoc: persistent local storage and multimodal documentary assistant."""
import hashlib

from core.governance import get_authorized_documents
from core.governance.access import verify_document_policy
from core.security.audit import audit_event

import pandas as pd
import streamlit as st

from embedding_models import (
    encode_images_with_provenance,
    encode_text_with_provenance, extract_for_index, image_encoding_profile, text_encoding_profile,
)
from managed_storage import SafeStorageError, safe_error
from ui.auth_ui import can_access, current_user, render_account, render_login, require_permission
from ui.governance_ui import render_governance
from ui.document_media import render_document_image
from ui.storage_management_ui import render_local_storage, render_storage_dashboard
from ui.workspace_ui import render_audit, render_configuration, render_evaluation, render_home, render_visual

from storage_config import DEFAULT_PDF

def invalidate(message):
    for key in ('agent_execution', 'agent_clarification', 'storage_summary', 'point_cursor'):
        st.session_state.pop(key, None)
    st.session_state['notice'] = message
    st.rerun()


def index_pdf(store, data, filename, *, replace_id=None, force=False):
    require_permission('documents:index')
    user = current_user()
    with st.status('Vérification du SHA-256 et de l’index existant…', expanded=True) as status:
        def extract(pdf, name):
            status.update(label='Extraction du texte, des tableaux et des images…')
            return extract_for_index(pdf, name)
        def text_vectors(values):
            status.update(label='Calcul et enregistrement des lots BGE-M3…')
            return encode_text_with_provenance(values)
        def visual_vectors(values):
            status.update(label='Calcul et enregistrement des lots CLIP…')
            return encode_images_with_provenance(values)
        try:
            doc, reused = store.index(data, filename, extract, text_vectors, visual_vectors,
                                      replace_id=replace_id, force=force,
                                      text_profile=text_encoding_profile, image_profile=image_encoding_profile)
            audit_event('document_index', 'success', user=user, document_id=doc['document_id'])
            status.update(label='Index validé et actif.' if not reused else 'Index existant réutilisé sans recalcul.',
                          state='complete')
            return doc, reused
        except Exception as error:
            audit_event('document_index', 'error', user=user, document_id=replace_id)
            status.update(label='Indexation interrompue ou refusée ; nouvelle version non activée.', state='error')
            # Show an actionable message instead of a raw traceback.
            st.error(safe_error(error))
            return None


def render_documents(store, scope):
    require_permission('documents:read')
    manage = can_access('documents:manage')
    if 'notice' in st.session_state:
        st.success(st.session_state.pop('notice'))

    st.title('Gestion documentaire' if manage else 'Documents')
    inventory = store.documents()
    existing = get_authorized_documents(current_user(), inventory)
    by_id = {d['document_id']: d for d in existing}
    if existing:
        st.dataframe(pd.DataFrame([{'Document': d['name'], 'État': d['status'],
            'Texte / tableaux': d['counts']['text'], 'Images': d['counts']['images'],
            'SHA-256': d['sha256'][:12]} for d in existing]), hide_index=True)
    upload = (st.file_uploader('Importer un PDF dans la bibliothèque locale', type=['pdf'],
                               key='upload_' + scope) if manage else None)
    if upload is not None:
        require_permission('documents:index')
        data = upload.getvalue()
        token = (scope, hashlib.sha256(data).hexdigest())
        attempted = st.session_state.get('index_attempt') == token
        retry = st.button("Réessayer l’indexation") if attempted and st.session_state.get('import_failed') else False
        if retry or (not attempted and st.button('Indexer le PDF importé', type='primary')):
            st.session_state['index_attempt'] = token
            result = index_pdf(store, data, upload.name)
            st.session_state['import_failed'] = result is None
            if result is not None:
                invalidate('PDF déjà indexé, index réutilisé.' if result[1] else 'PDF indexé dans la bibliothèque locale.')

    if manage and not inventory and DEFAULT_PDF.exists():
        st.info('Aucun document dans ce catalogue. Le manuel de démonstration peut être indexé sur demande.')
        if st.button('Indexer le manuel de démonstration'):
            require_permission('documents:index')
            if index_pdf(store, DEFAULT_PDF.read_bytes(), DEFAULT_PDF.name) is not None:
                invalidate('Manuel indexé dans la bibliothèque locale.')
    if not existing:
        st.info('Aucun document accessible. Ouvrez Gouvernance pour classifier les documents.' if manage
                else 'Aucun document accessible.')
        return

    selected_id = st.selectbox('Document à gérer' if manage else 'Document à consulter',
        list(by_id), key='manage_' + scope,
        format_func=lambda i: f"{by_id[i]['name']} · {by_id[i]['sha256'][:12]}")
    selected_doc = by_id[selected_id]
    generation = selected_doc['generation']
    expected = selected_doc['governance']

    def verify_selected():
        """Revérifier le droit de consulter la génération sélectionnée."""
        with store.snapshot():
            if not any(d['document_id'] == selected_id and d['generation'] == generation
                       for d in store.documents()):
                raise SafeStorageError('Le document a changé. Rechargez la page.')
            verify_document_policy(current_user(), selected_doc, expected)

    with st.expander('Rechercher dans ce document'):
        with st.form('document_search'):
            query = st.text_input('Termes ou question', max_chars=500)
            submitted = st.form_submit_button('Rechercher')
        if submitted:
            from core.rag import retrieve
            from core.security import guard_question, validate_question

            try:
                with st.spinner('Recherche dans les passages et tableaux…'), store.snapshot():
                    verify_selected()
                    result = retrieve(store, selected_id, guard_question(validate_question(query)),
                                      top_k=5, use_ocr=False)
                    verify_selected()
                audit_event('document_read', 'success', user=current_user(), document_id=selected_id)
                for proof in result['evidence']:
                    verify_selected()
                    st.caption(f"{proof['id']} · page {proof['page']} · {proof['type']}")
                    st.text(proof['content'])
                if not result['evidence']:
                    st.info('Aucune preuve pertinente.')
            except Exception as error:
                st.error(safe_error(error))

    if manage and st.button('Vérifier les références'):
        require_permission('documents:manage')
        try:
            verify_document_policy(current_user(), selected_doc, expected)
            errors = store.verify(selected_id)
            verify_document_policy(current_user(), selected_doc, expected)
            if errors:
                st.error('Références incomplètes ou incohérentes. Réindexez depuis le PDF source.')
            else:
                st.success('Références cohérentes.')
        except Exception as error:
            st.error(safe_error(error))

    require_permission('documents:read')
    try:
        with store.snapshot():
            if not any(d['document_id'] == selected_id and d['generation'] == generation
                       for d in store.documents()):
                raise SafeStorageError('Le document a changé. Rechargez la page.')
            verify_document_policy(current_user(), selected_doc, expected)
            texts, tables, images = store.load(selected_id)
            verify_document_policy(current_user(), selected_doc, expected)
        audit_event('document_read', 'success', user=current_user(), document_id=selected_id)
    except Exception as error:
        st.error(safe_error(error))
        st.stop()

    count_columns = st.columns(3)
    for column, label, records in zip(count_columns, ('Textes', 'Tableaux', 'Images'), (texts, tables, images)):
        column.metric(label, len(records))
    st.caption(f"Version {generation} · SHA-256 {selected_doc['sha256']}")
    if st.toggle('Prévisualiser une page du PDF'):
        import pymupdf
        try:
            with store.snapshot():
                verify_selected()
                with pymupdf.open(store.resolve(selected_doc['source_pdf'])) as pdf:
                    page = st.number_input('Page du PDF', 1, len(pdf))
                    picture = pdf[page - 1].get_pixmap().tobytes('png')
            render_document_image(picture, f'Page {page}', verify=verify_selected)
        except Exception as error:
            st.error(safe_error(error))
    with st.expander('Inventaire des éléments extraits'):
        st.dataframe(pd.DataFrame([{'page': x['page'], 'id': x['id'], 'type': x['type']}
                                  for x in [*texts, *tables, *images]]), hide_index=True)
        if images:
            image_id = st.selectbox('Image à examiner', range(len(images)),
                format_func=lambda i: f"{images[i]['id']} · page {images[i]['page']}")
            try:
                render_document_image(images[image_id]['bytes'], images[image_id]['id'], verify=verify_selected)
            except (PermissionError, SafeStorageError) as error:
                st.error(safe_error(error))
                st.stop()
        passages = {item['id']: item for item in [*texts, *tables]}
        if passages:
            passage_id = st.selectbox('Extrait à consulter', list(passages),
                                      format_func=lambda key: f"{key} · page {passages[key]['page']}")
            try:
                verify_selected()
            except (PermissionError, SafeStorageError) as error:
                st.error(safe_error(error))
                st.stop()
            st.text(passages[passage_id]['text'])

    if not manage:
        return

    with st.expander('Maintenance du document sélectionné'):
        reindex = st.checkbox('Je confirme la réindexation', key='reindex_' + generation)
        if st.button('Réindexer le document sélectionné', disabled=not reindex) and reindex:
            require_permission('documents:index')
            try:
                verify_document_policy(current_user(), selected_doc, expected)
                result = index_pdf(store, store.resolve(selected_doc['source_pdf']).read_bytes(), selected_doc['name'], force=True)
                if result is not None:
                    invalidate('Réindexation validée.')
            except Exception as error:
                st.error(safe_error(error))
        replacement = st.file_uploader('PDF de remplacement', type=['pdf'], key='replace_pdf_' + generation)
        replace = st.checkbox('Je confirme le remplacement', key='replace_confirm_' + generation)
        if (st.button('Valider le remplacement', disabled=not (replace and replacement is not None))
                and replace and replacement is not None):
            verify_document_policy(current_user(), selected_doc, expected)
            if index_pdf(store, replacement.getvalue(), replacement.name, replace_id=selected_id) is not None:
                invalidate('Remplacement validé dans la bibliothèque locale.')
        confirmed = st.checkbox('Je confirme la suppression dans le stockage actif', key='delete_' + scope + selected_id)
        if st.button('Supprimer le document', disabled=not confirmed) and confirmed:
            require_permission('documents:manage')
            try:
                store.delete(selected_id)
                audit_event('document_delete', 'success', user=current_user(), document_id=selected_id)
                invalidate('Document retiré du stockage actif. Sources archivées conservées.')
            except Exception as error:
                st.error(safe_error(error))



def main():
    st.set_page_config(page_title='MaintiDoc SAN', layout='wide', initial_sidebar_state='expanded')
    if current_user() is None:
        st.navigation([st.Page(render_login, title='Connexion', default=True)],
                      position='hidden').run()
        return

    from ui.agent_ui import render_agent, render_conversation_sidebar
    from ui.docker_services_ui import render_docker_services
    from storage_config import ollama_model

    def storage_page(render, permission):
        """Autoriser la vue avant l'ouverture du stockage."""
        require_permission(permission)
        render(*render_local_storage())

    def mcp_page():
        """Réserver le diagnostic MCP aux administrateurs."""
        require_permission('diagnostics:run')
        try:
            from ui.mcp_test_ui import render_mcp_test
        except (ModuleNotFoundError, ImportError) as error:
            if (error.name or '').split('.')[0] not in {'mcp', 'mcp_types', 'httpx2'}:
                raise
            st.error('Le diagnostic MCP nécessite le SDK et les dépendances de requirements-mcp.txt.')
            return
        render_mcp_test()

    def monitoring():
        require_permission('diagnostics:run')
        try:
            from ui.monitoring_ui import render_operational_metrics
        except ModuleNotFoundError as error:
            if error.name not in ('ui.monitoring_ui', 'core.monitoring'):
                raise
        else:
            render_operational_metrics()
        render_docker_services()
        if st.toggle('Inspecter les collections'):
            storage_page(render_storage_dashboard, 'diagnostics:run')
        render_audit(errors_only=True)

    def governance():
        storage_page(render_governance, 'documents:index')
        render_audit()

    def maintenance():
        require_permission('rag:query')
        st.title('Maintenance MCP')
        try:
            from ui.maintenance_ui import render_maintenance
        except ModuleNotFoundError as error:
            if error.name not in ('ui.maintenance_ui', 'core.maintenance'):
                raise
            st.write('Le serveur expose des outils de recherche documentaire et de réponse avec preuves.')
        else:
            render_maintenance()
        if can_access('diagnostics:run'):
            with st.expander('Diagnostic documentaire MCP'):
                mcp_page()

    assistant = st.Page(render_agent, title='Assistant IA', icon=':material/smart_toy:', url_path='assistant', default=True)
    documents = st.Page(lambda: storage_page(render_documents, 'documents:read'), title='Documents',
                        icon=':material/folder_open:', url_path='documents')
    mcp = st.Page(maintenance, title='Maintenance', icon=':material/hub:', url_path='test-mcp')
    home = st.Page(lambda: render_home((assistant, documents, mcp)), title='Accueil', icon=':material/home:')
    visual = st.Page(render_visual, title='Analyse visuelle', icon=':material/image_search:', url_path='analyse')
    pages = {'Espace utilisateur': [
        assistant, documents, visual, mcp, home,
    ]}
    if can_access('diagnostics:run'):
        pages['Administration'] = [
            st.Page(render_evaluation, title='Évaluation', icon=':material/analytics:', url_path='evaluation'),
            st.Page(governance, title='Sécurité et gouvernance',
                    icon=':material/policy:', url_path='gouvernance'),
            st.Page(monitoring, title='Monitoring', icon=':material/dns:', url_path='test-docker'),
            st.Page(render_configuration, title='Configuration', icon=':material/settings:', url_path='configuration'),
        ]
    navigation = st.navigation(pages, position='hidden')
    st.session_state['maintidoc_nav_installed'] = True
    st.markdown("""<style>
        [data-testid="stSidebar"] {min-width:270px; max-width:280px;}
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {background:#F2F4F5;}
        [data-testid="stSidebar"] [data-testid="stPageLink"] a {border-radius:9px; padding:.55rem .7rem;}
        [data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] {background:#D5E8E1; color:#246657;}
        [data-testid="stSidebar"] button {border-radius:9px;}
        .md-brand {display:flex; align-items:center; gap:12px; margin:8px 0 22px;}
        .md-logo {background:#246657; color:white; border-radius:12px; width:42px; height:42px; display:grid; place-items:center; font-size:23px; font-weight:700;}
        .md-brand strong {display:block; font-size:20px; line-height:1.1; color:#20252B;}
        .md-brand small {color:#737B84; font-size:12px;}
        body:has([data-testid="stChatInput"]) [data-testid="stMainBlockContainer"] {max-width:900px; padding-top:2.5rem;}
        [data-testid="stChatMessage"] {background:transparent; padding-left:0; padding-right:0;}
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction:row-reverse;}
        [data-testid="stChatMessageAvatarUser"] {display:none;}
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {background:#EAF2EF; border-radius:18px; padding:.8rem 1rem; max-width:75%; width:fit-content;}
        [data-testid="stChatMessageAvatarAssistant"] {background:#D5E8E1; color:#246657;}
        [data-testid="stChatInput"] {border-radius:20px; border-color:#DFE4E7;}
        [data-testid="stChatInput"] button[kind="primary"] {background:#246657; color:white; border-radius:50%;}
        [data-testid="stVerticalBlockBorderWrapper"] {border-color:#DFE4E7;}
        @media (max-width:700px) {[data-testid="stSidebar"] {min-width:0; max-width:none;}}
    </style>""", unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="md-brand"><div class="md-logo">M</div><div><strong>MaintiDoc</strong><small>SAN Assistant</small></div></div>', unsafe_allow_html=True)
        render_conversation_sidebar(part='new', assistant_page=assistant)
        for page in (assistant, documents, visual, mcp):
            st.page_link(page)
        render_conversation_sidebar(part='history', assistant_page=assistant)
        st.divider()
        if can_access('diagnostics:run'):
            with st.expander('Administration'):
                for page in pages['Administration']:
                    st.page_link(page)
                st.page_link(home)
                st.toggle('Outils de diagnostic', key='agent_diagnostics')
                st.caption('Les tests individuels sont disponibles dans Assistant IA.')
        else:
            st.page_link(home)
        render_account()
    navigation.run()


if __name__ == '__main__':
    main()
