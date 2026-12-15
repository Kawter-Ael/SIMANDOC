"""Assistant Agentic RAG avec stockage en lecture et état par session."""

from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
from threading import Lock
from time import perf_counter
from uuid import uuid4

import streamlit as st
from langsmith import tracing_context
from pydantic import ValidationError

from core import agent
from core.agents.models import generation_backend
from core.agents.conversation import smalltalk_reply as _smalltalk_reply
from core.agents.photo import inspect_photo, photo_question
from core.agents.providers import model_name, provider_settings
from ui.direct_ui import available_models, choose_model, render_direct
from core.security.authorization import has_permission
from core.agents.tracing import operations
from core.agents.orchestrator import build_multi_agent_graph
from core.governance import GovernanceError, get_authorized_documents
from core.governance.access import guarded_registry, verify_document_policy
from core.security.audit import audit_event
from core.security import SECURITY_CONFIG
from core.storage.snapshot import open_diagnostic_snapshot
from storage_config import IMAGE_MODEL, TEXT_MODEL, data_root, ollama_host, qdrant_server_url
from ui.test_limits import global_test_timeout
from core.security.authentication import accounts
from ui.auth_ui import can_access, current_session, current_user, require_permission
from ui.document_media import render_document_image


ROOT = Path(__file__).resolve().parents[1]
LAB_PYTHON = Path(sys.executable).resolve()
WINDOWS_TESSERACT = Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
SESSION = 'agent_execution'
TEST_LOCK = Lock()
STATUS = {
    'answered': 'Réponse validée', 'needs_clarification': 'Clarification nécessaire',
    'insufficient_evidence': 'Preuves insuffisantes', 'out_of_domain': 'Hors domaine',
    'technical_error': 'Erreur technique', 'generation_changed': 'Génération documentaire modifiée',
    'pending': 'En attente',
}
NODES = {
    'Analyse': agent.analyze_node, 'Planification': agent.plan_node, 'Recherche': agent.retrieve_node,
    'Évaluation': agent.evaluate_node, 'Reformulation': agent.rewrite_node, 'Clarification': agent.clarify_node,
    'Contexte': agent.context_node, 'Génération': agent.generate_node, 'Validation': agent.validate_node,
    'Finalisation': agent.finalize_node,
}
SEARCH_TOOLS = ('search_text', 'search_images', 'search_tables', 'search_hybrid')
CONVERSATION_KEYS = (SESSION, 'agent_chat_history', 'agent_chat_question', 'agent_clarification',
                     'agent_smalltalk_history', 'agent_smalltalk_owner', 'agent_chat_scope', 'agent_document',
                     'agent_mode', 'agent_direct_history', 'agent_direct_model',
                     'agent_rag_model', 'agent_rag_active_model', 'agent_cloud_scope')


def _conversation_store(username):
    """Isoler l'historique dans la session authentifiée, jamais entre comptes."""
    data = st.session_state.get('maintidoc_conversations')
    if not data or data['owner'] != username:
        for key in (*CONVERSATION_KEYS, 'agent_direct_cloud_confirm', 'agent_rag_cloud_confirm'):
            st.session_state.pop(key, None)
        identifier = uuid4().hex
        data = {'owner': username, 'active': identifier,
                'items': {identifier: {'title': 'Nouvelle conversation', 'state': {}}}}
        st.session_state['maintidoc_conversations'] = data
    return data


def _switch_conversation(data, identifier=None):
    """Sauvegarder et restaurer les seuls états de l'assistant."""
    current = data['items'][data['active']]
    current['state'] = {key: st.session_state[key] for key in CONVERSATION_KEYS if key in st.session_state}
    for key in ('agent_direct_cloud_confirm', 'agent_rag_cloud_confirm'):
        st.session_state.pop(key, None)
    for key in CONVERSATION_KEYS:
        st.session_state.pop(key, None)
    if identifier is None:
        identifier = uuid4().hex
        data['items'][identifier] = {'title': 'Nouvelle conversation', 'state': {}}
    data['active'] = identifier
    for key, value in data['items'][identifier]['state'].items():
        st.session_state[key] = value


def _conversation_title(question):
    data = _conversation_store(current_user()['username'])
    item = data['items'][data['active']]
    if item['title'] == 'Nouvelle conversation':
        title = ' '.join(question.split())
        item['title'] = title[:38] + ('…' if len(title) > 38 else '')


def render_conversation_sidebar(*, part='all', assistant_page=None):
    """Afficher uniquement les conversations dont le périmètre reste autorisé."""
    require_permission('rag:query')
    principal = current_user()
    data = _conversation_store(principal['username'])
    try:
        docs = {doc['document_id']: doc for doc in get_authorized_documents(principal, _catalog())}
    except (OSError, ValueError, KeyError, AttributeError):
        docs = {}
    for identifier, item in list(data['items'].items()):
        state = (st.session_state if identifier == data['active'] else item['state'])
        scope = state.get('agent_chat_scope')
        if scope:
            doc = docs.get(scope[0])
            if not doc or (doc['generation'], doc['governance'], principal['username']) != scope[1:]:
                if identifier == data['active']:
                    for key in CONVERSATION_KEYS:
                        st.session_state.pop(key, None)
                    item.update(title='Nouvelle conversation', state={})
                else:
                    del data['items'][identifier]
    if part in ('all', 'new'):
        if st.button('Nouvelle conversation', icon=':material/add:', width='stretch', key='conversation_new'):
            _switch_conversation(data)
            if assistant_page is not None:
                st.switch_page(assistant_page)
            st.rerun()
    if part == 'new':
        return
    st.caption('CONVERSATIONS')
    for identifier, item in reversed(list(data['items'].items())):
        if item['title'] != 'Nouvelle conversation':
            if st.button(item['title'], key='conversation_' + identifier, width='stretch',
                         type='secondary', disabled=identifier == data['active']):
                _switch_conversation(data, identifier)
                if assistant_page is not None:
                    st.switch_page(assistant_page)
                st.rerun()


def _catalog():
    """Lister le catalogue sans ouvrir le moteur ni déclencher la récupération."""
    try:
        manifest = (data_root() / 'documents.json').read_bytes()
    except FileNotFoundError:
        return []
    return list(json.loads(manifest)['documents'].values())


def _public(value):
    """Projeter les données inspectables, dont les preuves et les citations."""
    if isinstance(value, dict):
        hidden = {'response', 'affirmation', 'erreur_source', 'source_pdf', 'content_ref'}
        return {key: _public(item) for key, item in value.items() if key not in hidden}
    if isinstance(value, list):
        return [_public(item) for item in value]
    return value


def _error(error):
    st.error(f'Opération interrompue ({type(error).__name__}). Vérifiez les diagnostics et le document actif.')


def _verify_policy(document, principal):
    """Vérifier la génération active et la politique qui a autorisé le calcul."""
    raw = next((item for item in _catalog()
                if item["document_id"] == document["document_id"]
                and item["generation"] == document["generation"]), None)
    if raw is None:
        raise GovernanceError("La génération documentaire a changé.")
    verify_document_policy(principal, raw, document["governance"])


def _same_document(store, state):
    if not any(doc['document_id'] == state['document_id'] and doc['generation'] == state['generation_id']
               for doc in store.documents()):
        raise ValueError('Génération documentaire modifiée.')


def _run_workflow(graph, initial, progress):
    state = dict(initial)
    updates, attempts = [], []
    start = perf_counter()
    for event in agent.stream_agent(graph, initial):
        for node, update in event.items():
            before = {proof['id']: proof for proof in state['evidence']}
            state.update(update)
            updates.append({'nœud': node, 'mise à jour': _public(update)})
            if node == 'retrieve' and 'iteration' in update:
                attempts.append({
                    **state['search_history'][-1],
                    'outils appelés': state['trace'][-1].get('tools', []),
                    'preuves ajoutées ou enrichies': [
                        proof['id'] for proof in state['evidence'] if before.get(proof['id']) != proof],
                    'preuves accumulées': [proof['id'] for proof in state['evidence']],
                })
            if attempts and node == 'evaluate':
                attempts[-1]['évaluation'] = state['evaluation']
            if attempts and node == 'rewrite':
                attempts[-1]['reformulation'] = state['trace'][-1]['outcome']
            if attempts and node == 'finalize':
                attempts[-1]['arrêt'] = state['stop_reason']
            progress(node, state)
    return {'initial': initial, 'state': state, 'updates': updates, 'attempts': attempts,
            'seconds': round(perf_counter() - start, 3)}


def _progressive_run(graph, state):
    labels = {
        'analyze': 'Analyse de la demande terminée.',
        'plan': 'Plan prêt. Recherche documentaire en cours…',
        'retrieve': 'Recherche effectuée. Vérification des preuves…',
        'evaluate': 'Preuves évaluées.',
        'rewrite': 'Question reformulée. Nouvelle recherche…',
        'clarify': 'Une précision est nécessaire.',
        'context': 'Contexte prêt. Génération de la réponse…',
        'generate': 'Réponse générée. Validation des citations…',
        'validate': 'Vérification de la réponse terminée.',
        'finalize': 'Finalisation terminée.',
    }
    started = perf_counter()
    placeholder = st.empty()
    with placeholder.status('Analyse de votre question…', expanded=False) as status:
        def update(node, current):
            elapsed = perf_counter() - started
            status.update(label=f"{labels.get(node, 'Traitement en cours…')} ({elapsed:.1f} s)")

        try:
            run = _run_workflow(graph, state, update)
        except Exception:
            status.update(label='Exécution interrompue', state='error', expanded=False)
            raise
        final = run['state']['status']
        status.update(label=STATUS.get(final, 'Traitement terminé'), state='error' if final in (
            'technical_error', 'generation_changed') else 'complete', expanded=False)
    placeholder.empty()
    return run


def _node_missing(name, state):
    if name == 'Planification' and not state['classification']:
        return 'Exécutez l’analyse.'
    if name == 'Recherche' and not state['search_plan']:
        return 'Exécutez la planification.'
    if name == 'Évaluation' and not state['iteration']:
        return 'Exécutez au moins une recherche, même si elle ne remonte aucune preuve.'
    if name == 'Reformulation' and state['evidence_sufficient'] is not False:
        return 'Évaluez d’abord des preuves insuffisantes.'
    if name == 'Clarification' and not state['needs_clarification']:
        return 'Analysez d’abord une question ambiguë.'
    if name == 'Contexte' and state['evidence_sufficient'] is not True:
        return 'Évaluez d’abord des preuves suffisantes.'
    if name == 'Génération' and (not state['context'] or state['status'] != 'pending'):
        return 'Construisez d’abord un contexte exploitable.'
    if name == 'Validation' and (not state['response'] or state['status'] != 'pending'):
        return 'Exécutez d’abord la génération dans les tests individuels.'
    return None


def _individual(session, initial, analysis, plan, generation, verify):
    if initial is None:
        st.info('Saisissez une question et choisissez un document.')
        return
    state = session.get('individual', initial)
    test = st.selectbox('Responsabilité ou outil', ['Initialisation', 'Registre', *NODES,
                                                    *SEARCH_TOOLS, 'extract_ocr', 'rerank_evidence'])
    hits = session.get('test_hits') or state['hits']
    ids = [hit['id'] for hit in hits if hit['type'] == 'image' and
           (hit.get('score') or hit.get('dense_score') or 0) >= 0.2]
    images = (st.multiselect('Images issues de la recherche visuelle', list(dict.fromkeys(ids)),
                             max_selections=plan['ocr_limit']) if test == 'extract_ocr' else [])
    missing = _node_missing(test, state)
    if test == 'extract_ocr' and not images:
        missing = 'Exécutez la recherche visuelle, puis choisissez au moins une image pertinente.'
    if test == 'rerank_evidence' and not hits:
        missing = 'Exécutez d’abord une recherche.'
    if missing:
        st.info(missing)
    if st.button('Lancer le test individuel', disabled=not initial or bool(missing)):
        require_permission('diagnostics:run')
        try:
            verify()
            with open_diagnostic_snapshot() as store, tracing_context(enabled=False):
                _same_document(store, state)
                registry = guarded_registry(agent.create_tool_registry(store), verify)
                scope = {key: state[key] for key in ('document_id', 'generation_id')}
                if test == 'Initialisation':
                    state, result = initial, initial
                    session.pop('test_hits', None)
                elif test == 'Registre':
                    result = {name: {'description': tool.description, 'entrée': tool.args,
                                     'sortie': tool.metadata['output_schema']} for name, tool in registry.items()}
                elif test in NODES:
                    kwargs = {
                        'Analyse': analysis, 'Planification': {'registry': registry, **plan},
                        'Recherche': {'registry': registry, 'store': store},
                        'Clarification': {'document_title': analysis['document_title']},
                        'Reformulation': {'registry': registry, 'plan_options': plan},
                        'Contexte': {'registry': registry}, 'Génération': {'registry': registry, **generation},
                        'Validation': {'registry': registry},
                    }.get(test, {})
                    result = NODES[test](state, **kwargs)
                    state = state | result
                else:
                    params = {'question': state['current_query'], 'top_k': plan['top_k']}
                    if test == 'extract_ocr':
                        params = {'image_ids': images, 'language': plan['ocr_language']}
                    elif test == 'rerank_evidence':
                        params = {'question': state['current_query'], 'hits': hits[:agent.MAX_HITS]}
                    result = registry[test].invoke({**scope, **params})
                    if test in SEARCH_TOOLS:
                        session['test_hits'] = result['hits']
            verify()
            session.update(individual=state, individual_result={'test': test, 'résultat': _public(result)})
        except Exception as error:
            _error(error)
    if 'individual_result' in session:
        verify()
        st.json(session['individual_result'], expanded=False)


def _graph_view(graph, trace):
    visited = {(item['from'], item['to']) for item in trace if item['event'] == 'transition'}
    st.dataframe([{'Départ': edge.source, 'Arrivée': edge.target,
                   'Conditionnelle': edge.conditional, 'Parcourue': (edge.source, edge.target) in visited}
                  for edge in graph.get_graph().edges], hide_index=True)
    st.code(agent.agent_graph_mermaid(graph), language='text')


def _result(run, verify=None):
    """Afficher uniquement le résultat final autorisé, sans exposer les brouillons."""
    state = run['state']
    final = state.get('final_result') or {}
    status = state['status']
    if status == 'answered':
        st.markdown(final['answer'])
        _source_cards(final.get('citations', []), state.get('context', []) + state.get('evidence', []),
                      run.get('document_name', 'Document'), verify=verify, source_state=state,
                      key_prefix='current')
    elif final.get('clarification_question'):
        st.info(final['clarification_question'])
    elif status == 'insufficient_evidence':
        st.warning('Les preuves disponibles sont insuffisantes pour répondre de manière fiable. '
                   'Précisez votre question ou choisissez un autre document.')
    elif status == 'out_of_domain':
        st.info('Cette demande est hors du domaine de maintenance SAN.')
    elif status == 'technical_error':
        st.error('Le traitement a rencontré une erreur technique. Consultez le Monitoring ou relancez la demande.')
    elif status == 'generation_changed':
        st.warning('Le document a changé pendant le traitement. Relancez votre demande.')
    else:
        st.info('Aucune réponse validée disponible.')
    for uncertainty in final.get('uncertainties', []):
        st.text(uncertainty)
    if run.get('photo_report'):
        st.caption('Indices photo non confirmés comme diagnostic. Seules les réponses et citations PDF validées font foi.')
    _render_trace(run, verify)


def _render_trace(run, verify=None):
    """Afficher uniquement les evenements disponibles et autorises."""
    if not st.session_state.get('show_execution_traces', False) or not can_access('diagnostics:run'):
        return
    require_permission('diagnostics:run')
    if verify:
        verify()
    trace = run.get('state', {}).get('trace', [])
    if trace:
        with st.expander("Traces d'exécution", expanded=False):
            st.dataframe(list(operations(trace)), hide_index=True)
            st.caption(f"Durée : {run.get('seconds', 0):.1f} s")


def _result_diagnostics(run, verify):
    """Réserver les preuves brutes et les métriques aux utilisateurs habilités."""
    require_permission('diagnostics:run')
    verify()
    state = run['state']
    with st.expander('Détails techniques et preuves récupérées', expanded=False):
        
        st.subheader("Diagnostic du refus")

        st.code(
            json.dumps(
                {
                    "status": state.get("status"),
                    "intent": state.get("intent"),
                    "question": state.get("question"),
                    "evaluation": state.get("evaluation"),
                    "evidence_sufficient": state.get("evidence_sufficient"),
                    "validation": state.get("validation_status"),
                    "controle_final": state.get("validation"),
                    "stop_reason": state.get("stop_reason"),
                    "recherches": state.get("iteration"),
                    "duree": run.get("seconds"),
                    "preuves": [
                        {
                            "id": p.get("id"),
                            "page": p.get("page"),
                            "type": p.get("type"),
                            "content": p.get("content")
                        }
                        for p in state.get("evidence", [])
                    ]
                },
                ensure_ascii=False,
                indent=2
            ),
            language="json"
        )

        st.json({'validation': state.get('validation_status'), 'durée (s)': run['seconds'],
                 'stratégie': state.get('strategy'), 'recherches': state['iteration'],
                 'corrections': state.get('correction_count', 'Non applicable'),
                 'arrêt': state.get('stop_reason') or '—'}, expanded=False)
        checks = (state.get('validation') or {}).get('citations', [])
        if checks and state['status'] != 'answered':
            st.dataframe([{'ID': row['citation']['id'], 'Page': row['citation']['page'],
                           'Valide': row['valide']} for row in checks], hide_index=True)
        if state['errors']:
            st.warning('Une étape a échoué. Consultez le Monitoring.')
        if run.get('attempts'):
            st.caption('Tentatives de recherche')
            st.json(_public(run['attempts']), expanded=False)
        proofs = state.get('evidence', [])
        st.caption(f'{len(proofs)} preuve(s) récupérée(s)')
        for proof in proofs:
            st.text(f"{proof['id']} · page {proof['page']} · {proof['type']}"
                    + (' · OCR' if proof.get('extraction') == 'ocr' else ''))
            st.text(proof['content'])


def _source_assets(state, verify):
    if state['status'] != 'answered' or not can_access('documents:read'):
        return
    verify()
    cited = (state.get('final_result') or {}).get('citations', [])
    cited_ids = {item['id'] for item in cited}
    proofs = [proof for proof in [*state['context'], *state['evidence']]
              if proof['id'] in cited_ids]
    citations = sorted({item['page'] for item in cited})
    if citations and st.toggle('Consulter une page citée'):
        import pymupdf

        page = st.selectbox('Page citée', citations)
        try:
            require_permission('documents:read')
            with open_diagnostic_snapshot() as store:
                _same_document(store, state)
                verify()
                document = next(d for d in store.documents() if d['document_id'] == state['document_id'])
                with pymupdf.open(store.resolve(document['source_pdf'])) as pdf:
                    data = pdf[page - 1].get_pixmap().tobytes('png')
            render_document_image(data, f'Page {page}', verify=verify)
        except Exception as error:
            _error(error)
    selected = {kind: set(list(dict.fromkeys(proof['id'] for proof in proofs if proof['type'] == kind))[:limit])
                for kind, limit in (('image', 2), ('tableau', agent.MAX_PROOFS))}
    if any(selected.values()) and st.button('Afficher les tableaux et images associés'):
        require_permission('documents:read')
        try:
            with open_diagnostic_snapshot() as store:
                _same_document(store, state)
                verify()
                _, tables, images = store.load(state['document_id'])
                verify()
                audit_event('document_read', 'success', user=current_user(), document_id=state['document_id'])
                for table in tables:
                    if table['id'] in selected['tableau']:
                        st.caption(f"{table['id']} · page {table['page']}")
                        st.dataframe(table.get('rows') or [[table['text']]], hide_index=True)
                for image in images:
                    if image['id'] in selected['image']:
                        render_document_image(image['bytes'], f"{image['id']} · page {image['page']}", verify=verify)
        except Exception as error:
            _error(error)


def _diagnostics():
    from huggingface_hub import try_to_load_from_cache
    from ollama import Client
    import pymupdf

    rows = {'Python': sys.executable, 'Interpréteur Lab1': Path(sys.executable).resolve() == LAB_PYTHON.resolve(),
            'Cache de modèles hors ligne': os.getenv('HF_HUB_OFFLINE') == '1'}
    for package in ('langgraph', 'langchain-core', 'qdrant-client', 'pymupdf'):
        try:
            rows[package] = version(package)
        except PackageNotFoundError:
            rows[package] = 'Absent'
    for name, filename, cache in (
        (TEXT_MODEL, 'config.json', os.getenv('LLAMA_INDEX_CACHE_DIR')),
        (IMAGE_MODEL, 'modules.json', os.getenv('SENTENCE_TRANSFORMERS_HOME')),
    ):
        rows[name] = 'Configuration en cache' if isinstance(
            try_to_load_from_cache(name, filename, cache_dir=cache), str
        ) else 'Configuration introuvable dans le cache local'
    try:
        rows['Modèles Ollama locaux'] = [item.model for item in Client(host=ollama_host(), timeout=5).list().models]
    except Exception as error:
        rows['Ollama'] = type(error).__name__
    try:
        if (data_root() / 'documents.json').is_file():
            with open_diagnostic_snapshot() as store:
                collections = store.client.get_collections().collections
                rows['Qdrant'] = f'{len(collections)} collection(s) · {len(store.documents())} document(s)'
        else:
            rows['Qdrant'] = 'Catalogue absent'
    except Exception as error:
        rows['Qdrant'] = type(error).__name__
    command = shutil.which('tesseract')
    rows['Tesseract dans le PATH'] = bool(command)
    executable = command or (str(WINDOWS_TESSERACT) if WINDOWS_TESSERACT.is_file() else None)
    if executable:
        try:
            process = subprocess.run([executable, '--list-langs'], capture_output=True, text=True,
                                     timeout=10, encoding='utf-8', errors='replace')
            rows['Langues Tesseract'] = process.stdout.splitlines()[1:] if process.returncode == 0 else (
                f'Code de sortie {process.returncode}')
        except (OSError, subprocess.TimeoutExpired) as error:
            rows['Langues Tesseract'] = type(error).__name__
    try:
        rows['Données accessibles à PyMuPDF'] = bool(pymupdf.get_tessdata(os.getenv('TESSDATA_PREFIX')))
    except RuntimeError:
        rows['Données accessibles à PyMuPDF'] = False
    return rows


def _run_tests(full):
    if not LAB_PYTHON.is_file():
        raise FileNotFoundError('Interpréteur Lab1')
    args = ['discover', '-s', 'tests', '-p', 'test_*.py'] if full else ['tests.test_agent']
    if not TEST_LOCK.acquire(blocking=False):
        raise RuntimeError('Des tests sont déjà en cours.')
    start = perf_counter()
    try:
        proc = subprocess.run([str(LAB_PYTHON), '-B', '-m', 'unittest', *args, '-v'],
                              cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace',
                              env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                              timeout=global_test_timeout() if full else 180)
    finally:
        TEST_LOCK.release()
    count = re.search(r'Ran (\d+) tests? in ([\d.]+)s', proc.stdout)
    summary = re.search(r'^FAILED \(([^\n]+)\)', proc.stdout, re.MULTILINE)
    stats = {name: int(value) for name, value in re.findall(
        r'(failures|errors|skipped|expected failures|unexpected successes)=(\d+)',
        summary.group(1) if summary else proc.stdout)}
    # Plusieurs sous-tests en échec peuvent appartenir à une seule méthode.
    failed = set(re.findall(r'^(?:FAIL|ERROR): (\S+ \([^)]+\))', proc.stdout, re.MULTILINE))
    total = int(count.group(1)) if count else None
    passed = (max(0, total - (len(failed) or stats.get('failures', 0) + stats.get('errors', 0))
                  - sum(stats.get(name, 0) for name in ('skipped', 'expected failures', 'unexpected successes')))
              if total is not None else None)
    return {'tests': total, 'réussites': passed,
            'échecs': stats.get('failures', 0), 'erreurs': stats.get('errors', 0),
            'durée (s)': float(count.group(2)) if count else round(perf_counter() - start, 3),
            'sortie': proc.stdout, 'code': proc.returncode}





def _display_excerpt(proof):
    """Aérer la présentation d'une ligne extraite, sans modifier la preuve stockée."""
    content = proof.get('content', '')
    if proof.get('type') != 'tableau':
        return content
    content = content.replace('Valeurdedémonstration', 'Valeur de démonstration')
    content = content.replace('Valeurdereference', 'Valeur de référence')
    content = re.sub(r'(?<=\d)(?=[^\W\d_])', ' ', content, flags=re.UNICODE)
    content = re.sub(r'(?<=à)(?=[A-Z])', ' ', content)
    return content.replace(' | ', '\n')


def _source_cards(citations, evidence, document_name, *, verify=None, source_state=None, key_prefix='source'):
    """Présenter uniquement les preuves citées et dédupliquées."""
    by_key = {}
    for item in evidence:
        # Le contexte transmis au modèle précède les autres preuves récupérées.
        by_key.setdefault((item.get('id'), item.get('page')), item)
    selected, seen = [], set()
    for citation in citations:
        key = (citation.get('id'), citation.get('page'))
        if key not in seen and key in by_key:
            seen.add(key)
            selected.append(by_key[key])
    if selected:
        st.caption('Sources documentaires')
        for proof in selected:
            with st.container(border=True):
                safe_name = re.sub(r'([\\`*_{}\[\]()#+\-.!|>])', r'\\\1', document_name)
                st.markdown(f'**{safe_name}**')
                st.caption(f"Page {proof['page']} · {proof['id']} · {proof.get('type', 'texte').capitalize()}")
                if verify and source_state and can_access('documents:read'):
                    key = f"{key_prefix}_{proof['id']}_{proof['page']}"
                    if st.toggle('Consulter la preuve', key=key):
                        try:
                            require_permission('documents:read')
                            verify()
                            with open_diagnostic_snapshot() as store:
                                _same_document(store, source_state)
                                verify()
                                document = next(d for d in store.documents()
                                                if d['document_id'] == source_state['document_id'])
                                if proof.get('type') == 'tableau':
                                    _, tables, _ = store.load(source_state['document_id'])
                                    table = next((t for t in tables if t['id'] == proof['id']
                                                  and t['page'] == proof['page']), None)
                                    if table and table.get('rows'):
                                        st.dataframe(table['rows'], hide_index=True)
                                import pymupdf
                                with pymupdf.open(store.resolve(document['source_pdf'])) as pdf:
                                    data = pdf[proof['page'] - 1].get_pixmap().tobytes('png')
                            verify()
                            st.caption('Extrait original')
                            st.text(proof.get('content', ''))
                            render_document_image(data, f"Page {proof['page']}", verify=verify)
                        except Exception as error:
                            _error(error)


def _render_history(items, verify=None):
    """Afficher les échanges déjà autorisés par l'appelant."""
    for item in sorted(items, key=lambda item: item.get('turn', 0)):
        if verify is not None:
            verify()
        with st.chat_message('user'):
            st.text(item['question'])
        with st.chat_message('assistant', avatar=':material/support_agent:'):
            st.markdown(item['answer'])
            _source_cards(item.get('citations', []), item.get('evidence', []),
                          item.get('document_name', 'Document'), verify=verify,
                          source_state=item.get('source_state'), key_prefix=f"history_{item.get('turn')}")
            if item.get('run'):
                final = item['run']['state'].get('final_result') or {}
                for note in final.get('uncertainties', []):
                    st.text(note)
                _render_trace(item['run'], verify)


def render_agent():
    require_permission('rag:query')
    conversation = _conversation_store(current_user()['username'])
    modes = {'rag': 'RAG · Assistant documentaire', 'direct': 'Sans RAG · Assistant IA'}
    mode_key = 'agent_mode_widget_' + conversation['active']
    if mode_key not in st.session_state:
        st.session_state[mode_key] = st.session_state.get('agent_mode', 'rag')
    _, header = st.columns([4, 1])
    settings = header.popover('Paramètres', icon=':material/settings:', use_container_width=True)
    with settings:
        selected_mode = st.radio('Mode de fonctionnement', list(modes),
                                 format_func=modes.__getitem__, key=mode_key)
        if can_access('diagnostics:run'):
            st.caption('Affichage et diagnostic')
            st.toggle("Afficher les traces d'exécution", key='show_execution_traces')
    st.session_state['agent_mode'] = selected_mode
    if selected_mode == 'direct':
        render_direct(_conversation_title, settings=settings)
        return
    st.title('Assistant documentaire')
    prompt = st.chat_input('Posez votre question…',
                           max_chars=SECURITY_CONFIG.max_question_length)
    if prompt:
        _conversation_title(prompt)
   
    # Les échanges non documentaires sont isolés par compte, sans citations.
    username = current_user()['username']
    if st.session_state.get('agent_smalltalk_owner') != username:
        st.session_state.pop('agent_smalltalk_history', None)
        st.session_state['agent_smalltalk_owner'] = username
    smalltalk = st.session_state.setdefault('agent_smalltalk_history', [])
    direct_reply = _smalltalk_reply(prompt)
    if direct_reply is not None:
        smalltalk[:] = [*smalltalk, {'question': prompt, 'answer': direct_reply,
                                    'citations': [], 'turn': perf_counter()}][-12:]
        for name in (SESSION, 'agent_chat_question', 'agent_clarification'):
            st.session_state.pop(name, None)
        prompt = None  # Ne jamais déclencher le graphe pour une salutation.

    try:
        docs = get_authorized_documents(current_user(), _catalog())
    except (OSError, ValueError, KeyError, AttributeError) as error:
        _render_history(smalltalk)
        _error(error)
        return
    if not docs:
        st.session_state.pop(SESSION, None)
        for name in ('agent_clarification', 'agent_chat_history', 'agent_chat_question', 'agent_chat_scope'):
            st.session_state.pop(name, None)
        _render_history(smalltalk)
        if can_access('documents:manage'):
            st.info('Importez un PDF puis classifiez-le dans Gouvernance pour interroger l’agent.')
        else:
            st.info('Un document doit être indexé dans le catalogue pour interroger l’agent.')
        return
    by_id = {doc['document_id']: doc for doc in docs}
    backend = 'Qdrant Server configuré' if qdrant_server_url() else 'Qdrant Local · copie temporaire'
    with settings:
        key = st.selectbox('Document', list(by_id), key='agent_document', format_func=lambda value: by_id[value]['name'])
        doc = by_id[key]
        public = (doc.get('governance') or {}).get('classification') == 'public'
        choices = available_models(allow_groq=public and can_access('diagnostics:run'))
        choice = choose_model(choices, 'agent_rag_model')
    chosen_model = model_name(choice)
    label = f"Modèle sélectionné : {chosen_model} · {'Groq cloud (texte)' if choice == 'groq' else 'Ollama local'} · RAG"
    cloud_scope = (key, doc['generation'], choice, chosen_model)
    if st.session_state.get('agent_cloud_scope') != cloud_scope:
        st.session_state.pop('agent_rag_cloud_confirm', None)
        st.session_state['agent_cloud_scope'] = cloud_scope
    if choice == 'groq':
        cloud_confirmed = st.checkbox('Je confirme que la question peut être transmise à Groq avec les preuves publiques.',
                                     key='agent_rag_cloud_confirm')
    else:
        cloud_confirmed = False
    if can_access('diagnostics:run') and not public:
        st.caption('Groq désactivé pour ce document : traitement local obligatoire.')
    if st.session_state.get('agent_rag_active_model') != (choice, chosen_model):
        for name in (SESSION, 'agent_chat_question', 'agent_clarification'):
            st.session_state.pop(name, None)
        st.session_state['agent_rag_active_model'] = (choice, chosen_model)
    if prompt and choice == 'groq' and not cloud_confirmed:
        st.warning('Confirmez l’autorisation d’envoi à Groq avant de soumettre la question.')
        prompt = None
    photo_report = None
    with st.expander('Ajouter une photo ou un schéma (analyse locale)'):
        photo_scope = f"{current_user()['username']}:{conversation['active']}:{key}:{doc['generation']}"
        upload = st.file_uploader('Photo PNG ou JPEG', type=['png', 'jpg', 'jpeg'],
                                  max_upload_size=10, key='rag_photo_' + photo_scope)
        photo_text = st.text_input('Question sur la photo (facultative)', max_chars=3500,
                                   key='rag_photo_question_' + photo_scope)
        st.caption('OCR et CLIP restent locaux. La similarité visuelle est une hypothèse, pas un diagnostic. '
                   'Seuls les identifiants OCR également présents dans le document peuvent compléter la question.')
        if choice == 'groq':
            st.caption('Avec votre accord ci-dessus, la question et ces identifiants seront transmis à Groq, jamais les pixels ni le texte OCR brut.')
        if st.button('Analyser la photo et interroger le document', disabled=upload is None or (choice == 'groq' and not cloud_confirmed)):
            try:
                require_permission('rag:query')
                def verify_photo():
                    require_permission('documents:read')
                    _verify_policy(doc, current_user())
                verify_photo()
                with st.spinner('OCR et rapprochement visuel local…'):
                    with open_diagnostic_snapshot() as photo_store:
                        photo_report = inspect_photo(upload.getvalue(), photo_store, doc, verify_photo)
                verify_photo()
                for warning in photo_report['warnings']:
                    st.warning(warning)
                if photo_report['codes']:
                    st.text('Identifiants OCR à confirmer : ' + ', '.join(photo_report['codes']).upper())
                if photo_report['matches']:
                    st.caption('Pages visuellement similaires (hypothèses CLIP, non vérifiées)')
                    st.dataframe(photo_report['matches'], hide_index=True)
                if not photo_report['codes']:
                    st.warning('Aucun identifiant OCR confirmé par le corpus. La photo seule ne permet pas '
                               'de déterminer une panne. Précisez le modèle, le code ou le symptôme ; '
                               'une question textuelle reste possible.')
                candidate = photo_question(photo_text, photo_report)
                if candidate:
                    prompt = candidate
            except Exception as error:
                _error(error)
    chat_scope = (key, doc['generation'], doc['governance'], current_user()['username'])
    if st.session_state.get('agent_chat_scope') != chat_scope:
        for name in ('agent_chat_history', 'agent_chat_question'):
            st.session_state.pop(name, None)
        st.session_state['agent_chat_scope'] = chat_scope
    if prompt:
        st.session_state['agent_chat_question'] = prompt
    question = st.session_state.get('agent_chat_question', '')
    history = st.session_state.setdefault('agent_chat_history', [])
    diagnostics = False
    if can_access('diagnostics:run'):
        if not st.session_state.get('maintidoc_nav_installed'):
            st.sidebar.toggle('Outils de diagnostic', key='agent_diagnostics')
        diagnostics = st.session_state.get('agent_diagnostics', False)
    mode, searches, top_k = 'Déterministe', agent.MAX_SEARCHES, 8
    ocr_limit, language, correction = agent.DEFAULT_OCR_LIMIT, 'fra+eng', True
    num_ctx, num_predict = 4096, 512
    if can_access('diagnostics:run'):
        require_permission('diagnostics:run')
        with settings.expander('Paramètres de l’agent'):
            st.caption(f"{backend} · Génération {doc['generation']}")
            left, right = st.columns(2)
            mode = left.selectbox('Classification', ['Déterministe', 'Qwen3.5 local'])
            searches = right.slider('Recherches maximales', 1, agent.MAX_SEARCHES, searches)
            top_k = left.number_input('Résultats par recherche', 1, agent.MAX_HITS, top_k)
            ocr_limit = right.number_input('Images OCR maximales', 1, agent.MAX_OCR_IMAGES, ocr_limit)
            language = left.selectbox('Langues OCR', ['fra+eng', 'fra', 'eng', 'eng+fra'])
            correction = right.checkbox('Autoriser une correction', value=True)
            num_ctx = left.number_input('Fenêtre de contexte Ollama', 1024, 4096, num_ctx, step=256)
            num_predict = right.number_input('Tokens de sortie maximaux', 32, 700, num_predict)
    initial = None
    if question and (choice != 'groq' or cloud_confirmed):
        try:
            initial = agent.initialize_state(question, doc['document_id'], doc['generation'],
                                             max_iterations=searches, history=[
                {'role': 'user', 'content': item['question']} for item in history
                if item['question'] != question and choice != 'groq' and
                item.get('model_label', label) == label][-3:])
        except ValidationError as error:
            st.error(error.errors(include_input=False)[0]['msg'])
    if initial is not None:
        initial['max_corrections'] = int(correction)
        if photo_report is not None:
            initial['photo_pages'] = list(dict.fromkeys(row['page'] for row in photo_report['matches']))[:3]
    analysis = {'use_ollama': mode != 'Déterministe', 'document_title': doc['name']}
    plan = {'top_k': top_k, 'ocr_limit': ocr_limit, 'ocr_language': language}
    generation = {'num_ctx': num_ctx, 'num_predict': num_predict}
    identity = (backend, key, doc['generation'], doc['governance'], current_user(), question, mode,
                searches, correction, top_k, ocr_limit, language, num_ctx, num_predict, choice, chosen_model, cloud_confirmed)
    if (diagnostics and st.button('Réinitialiser l’exécution courante')) or st.session_state.get(
            SESSION, {}).get('identity') != identity:
        st.session_state[SESSION] = {'identity': identity}
        st.session_state.pop('agent_clarification', None)
    session = st.session_state[SESSION]

    authenticated = current_session()

    def verify():
        """Appliquer la politique courante à l’exécution et à son affichage."""
        matches = accounts(authenticated.username) if authenticated and not authenticated.expired() else []
        principal = matches[0] if matches else None
        _verify_policy(doc, principal)
        return principal

    def authorize_cloud():
        # LangGraph may invoke this callback outside the Streamlit script thread.
        # verify() re-reads the account and document policy using the captured session.
        principal = verify()
        if (not cloud_confirmed or not has_permission(principal, 'diagnostics:run')
                or not provider_settings().groq_ready or model_name('groq') != chosen_model):
            raise PermissionError('Envoi distant non autorisé.')

    try:
        verify()
    except GovernanceError as error:
        st.session_state.pop(SESSION, None)
        _error(error)
        return
    if diagnostics:
        with st.expander('Tests individuels (modèle local configuré)'):
            _individual(session, initial, analysis, plan, generation, verify)

    def run(*, clarification=None):
        """Revérifier l'autorisation avant d'ouvrir le stockage et d'exécuter le graphe."""
        require_permission('rag:query')
        user = current_user()
        try:
            verify()
            if choice == 'groq':
                authorize_cloud()
            with open_diagnostic_snapshot() as store:
                previous = session.get('run', {}).get('state')
                state = (agent.prepare_clarification_resume(previous, clarification, store=store)
                         if clarification else initial)
                if clarification:
                    state['max_corrections'] = int(correction)
                else:
                    _same_document(store, state)
                registry = guarded_registry(agent.create_tool_registry(
                    store, model=chosen_model if choice != 'groq' else None,
                    generate=generation_backend(doc, verify, backend='groq' if choice == 'groq' else 'ollama',
                                                authorize_cloud=authorize_cloud if choice == 'groq' else None)), verify)
                graph = build_multi_agent_graph(store, registry=registry, classification_options=analysis,
                                                plan_options=plan, generation_options=generation, verify=verify)
                result = _progressive_run(graph, state)
            verify()
            if choice == 'groq':
                authorize_cloud()
            result['model_label'] = label
            result['document_name'] = doc['name']
            if photo_report is not None:
                result['photo_report'] = photo_report
            session['run'] = result
            if result['state']['status'] == 'answered':
                final = result['state']['final_result']
                history[:] = [*history, {'question': clarification or question,
                                        'answer': final['answer'], 'citations': final['citations'],
                                        'evidence': result['state'].get('context', []) + result['state'].get('evidence', []),
                                        'document_name': doc['name'], 'seconds': result['seconds'], 'model_label': label,
                                        'source_state': {'document_id': key, 'generation_id': doc['generation']},
                                        'run': result, 'turn': perf_counter()}][-12:]
            else:
                status = result['state']['status']
                final = result['state'].get('final_result') or {}
                message = (final.get('clarification_question') or result['state'].get('clarification_question') or {
                    'insufficient_evidence': 'Les preuves disponibles sont insuffisantes pour répondre de manière fiable.',
                    'out_of_domain': 'Cette demande est hors du domaine de maintenance SAN.',
                    'technical_error': 'Le traitement a rencontré une erreur technique.',
                    'generation_changed': 'Le document a changé pendant le traitement. Relancez votre demande.',
                }.get(status, 'Aucune réponse validée disponible.'))
                if (choice == 'groq' and status == 'insufficient_evidence'
                        and result['state'].get('intent') in ('visual', 'multimodal', 'ocr')):
                    message = ('Les preuves textuelles ou OCR ne suffisent pas. Groq est configuré '
                               'en mode texte et ne peut pas examiner les images ; choisissez un modèle '
                               'compatible avec les images ou précisez votre question.')
                history[:] = [*history, {'question': clarification or question, 'answer': message,
                                        'citations': [], 'seconds': result['seconds'], 'model_label': label,
                                        'run': result, 'turn': perf_counter()}][-12:]
            outcome = 'error' if result['state']['status'] == 'technical_error' else 'success'
            audit_event('rag_query', outcome, user=user, document_id=key)
        except Exception as error:
            session.pop('run', None)
            audit_event('rag_query', 'denied' if isinstance(error, GovernanceError) else 'error',
                        user=user, document_id=key)
            _error(error)

    verify()
    last_answer_visible = not prompt and bool(session.get('run'))
    previous_history = history[:-1] if last_answer_visible else history
    _render_history([*smalltalk, *previous_history], verify=verify)
    if question:
        with st.chat_message('user'):
            st.text(question)
    if question:
        if initial is not None and (prompt or st.button('Relancer la demande')):
            run()
        previous = session.get('run')
        if previous and previous['state']['status'] == 'needs_clarification':
            st.info(previous['state']['clarification_question'])
            detail = st.text_input('Précision', key='agent_clarification',
                                   max_chars=SECURITY_CONFIG.max_question_length)
            if st.button('Continuer après clarification', disabled=not detail):
                run(clarification=detail)
    try:
        verify()
    except GovernanceError as error:
        st.session_state.pop(SESSION, None)
        _error(error)
        return
    current = session.get('run')
    state = current['state'] if current else None
    if current:
        with st.chat_message('assistant', avatar=':material/support_agent:'):
            _result(current, verify)
    if not diagnostics:
        return
    require_permission('diagnostics:run')
    verify()
    if current:
        _result_diagnostics(current, verify)
    with st.expander('Graphe LangGraph', expanded=False):
        if st.button('Afficher le graphe compilé') or session.get('graph_visible'):
            try:
                graph = build_multi_agent_graph(None)
                _graph_view(graph, state['trace'] if state and st.session_state.get('show_execution_traces', False) else [])
                session['graph_visible'] = True
            except (ValueError, TypeError) as error:
                _error(error)
    with st.expander('Diagnostic et résultats des tests'):
        if st.button('Vérifier l’environnement'):
            require_permission('diagnostics:run')
            session['diagnostics'] = _diagnostics()
        if 'diagnostics' in session:
            st.json(session['diagnostics'])
            if not session['diagnostics']['Tesseract dans le PATH'] and WINDOWS_TESSERACT.is_file():
                st.info('Tesseract est installé. Ces commandes configurent la session PowerShell de lancement.')
                st.code('$env:Path = "C:\\Program Files\\Tesseract-OCR;$env:Path"\n'
                        '$env:TESSDATA_PREFIX = "C:\\Program Files\\Tesseract-OCR\\tessdata"', language='powershell')
        targeted = st.button('Lancer les tests de l’agent')
        full = st.button('Lancer les tests de régression globaux')
        if targeted or full:
            require_permission('diagnostics:run')
            if full:
                session.pop('tests', None)
            try:
                session['tests'] = _run_tests(full)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                _error(error)
        if 'tests' in session:
            report = session['tests']
            st.write({key: value for key, value in report.items() if key != 'sortie'})
            st.code(report['sortie'], language='text')
