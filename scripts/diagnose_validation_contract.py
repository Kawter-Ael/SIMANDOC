"""Diagnostic des affirmations sur le seul manuel de test public déjà indexé."""
import json
import os
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
from core import agent
from core.agents.models import generation_backend
from core.agents.orchestrator import build_multi_agent_graph
from core.governance import enrich_document
from core.governance.access import guarded_registry, verify_document_policy
from core.security.authentication import accounts
from core.security.authorization import require_permission
from core.storage.snapshot import open_diagnostic_snapshot

CASES = [
    ('meaning', 'Que signifie EV-11 ?'),
    ('level', 'Quel est le niveau d’alerte du code EV-11 ?'),
    ('action', 'Quelle est la procédure associée à EV-11 ?'),
    ('complete', 'Que signifie le code EV-11, quel est son niveau d’alerte et quelle est la procédure de diagnostic associée ?'),
    ('steps', 'Quelles sont les étapes de DIAG-FC-02 ?'),
    ('absent', 'Que signifie le code inexistant EV-9999 ?'),
]
backend = os.getenv('DIAG_BACKEND', 'groq')
selected = set(os.getenv('DIAG_CASES', '').split(',')) - {''}
with open_diagnostic_snapshot() as store:
    raw = next(d for d in store.documents() if d['name'] == 'Manuel_SAN_FC_3000_Test_MaintiDoc.pdf')
    doc = enrich_document(raw)
    if (doc.get('governance') or {}).get('classification') != 'public':
        raise PermissionError('Le diagnostic exige le manuel de test public.')
    principal = next(u for u in accounts() if u['role'] == 'admin')
    def verify():
        require_permission(principal, 'rag:query')
        require_permission(principal, 'diagnostics:run')
        return verify_document_policy(principal, raw, doc['governance'])
    generator = generation_backend(doc, verify, backend=backend,
                                   authorize_cloud=verify if backend == 'groq' else None)
    registry = guarded_registry(agent.create_tool_registry(store, generate=generator), verify)
    graph = build_multi_agent_graph(store, registry=registry, verify=verify,
        classification_options={'use_ollama': False, 'document_title': doc['name']},
        plan_options={'top_k': 8, 'ocr_limit': agent.MAX_OCR_IMAGES, 'ocr_language': 'fra+eng'},
        generation_options={'num_ctx': 4096, 'num_predict': 512})
    for name, question in CASES:
        if selected and name not in selected:
            continue
        print(json.dumps({'case': name, 'backend': backend, 'event': 'start'}), flush=True)
        initial = agent.initialize_state(question, doc['document_id'], doc['generation'],
                                         max_iterations=agent.MAX_SEARCHES)
        try:
            state = graph.invoke(initial, config=agent._graph_config(agent.GRAPH_RECURSION_LIMIT))
            context = state.get('context') or []
            response = state.get('response') or {}
            report = state.get('validation') or {}
            print(json.dumps({'case': name, 'backend': backend, 'result': state.get('final_result'),
                'rejected_claims': [x['affirmation'] for x in report.get('affirmations', [])
                                    if not x['passage_retrouvé']],
                'citations': response.get('citations'),
                'public_cited_evidence': [{'id': p['id'], 'page': p['page'], 'content': p['content']}
                    for p in context if {'id': p['id'], 'page': p['page']} in response.get('citations', [])],
                'searches': state.get('iteration'), 'corrections': state.get('correction_count'),
                'trace': [{k: row[k] for k in ('event', 'outcome', 'exception_type', 'http_status', 'provider_code', 'tokens') if k in row}
                          for row in state.get('trace', []) if row.get('event') in ('retrieve', 'generate', 'validate')]},
                ensure_ascii=True), flush=True)
        except Exception as error:
            print(json.dumps({'case': name, 'error_type': type(error).__name__,
                              'http_status': getattr(error, 'status_code', None)}), flush=True)
