"""Évaluation du manuel public existant, sans réindexation ni brouillons enregistrés."""
import json
import os
from time import perf_counter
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
 ('count', 'Combien de contrôleurs possède le SAN-LAB 2000 ?'),
 ('Q01', 'Quel est le rôle des deux fabrics ?'),
 ('Q02', 'Où intervient le zoning ?'),
 ('Q03', 'Que signifie MPIO ?'),
 ('Q04', 'Le disque B03 a-t-il un antécédent ?'),
 ('Q05', 'Quel est le sens de AL-01 ?'),
 ('Q06', 'Le voyant orange permet-il un diagnostic certain ?'),
 ('Q07', 'Que faut-il vérifier avant un ticket ?'),
 ('Q08', 'Qui doit approuver la création du ticket ?'),
 ('Q09', 'Quelle procédure correspond à une perte de chemin ?'),
 ('Q10', 'Peut-on déclencher un failover depuis MaintiDoc ?'),
 ('Q11', 'Quelle alerte touche la capacité ?'),
 ('Q12', 'Quels éléments retrouve-t-on dans le ticket exemple ?'),
 ('absent', 'Quel est le seuil exact de température du SAN-LAB 2000 ?'),
]
backend = os.getenv('DIAG_BACKEND', 'groq')
selected = set(os.getenv('DIAG_CASES', '').split(',')) - {''}
with open_diagnostic_snapshot() as store:
    docs = [enrich_document(d) for d in store.documents()
            if d['name'] == 'Manuel_Maintenance_SAN_Projet_Integrateur.pdf']
    public = [d for d in docs if (d.get('governance') or {}).get('classification') == 'public']
    if len(public) != 1:
        raise RuntimeError('Le manuel public doit être unique.')
    doc = public[0]
    raw = next(d for d in store.documents() if d['document_id'] == doc['document_id'])
    principal = next(u for u in accounts() if u['role'] == 'admin')
    def verify():
        require_permission(principal, 'rag:query')
        require_permission(principal, 'diagnostics:run')
        return verify_document_policy(principal, raw, doc['governance'])
    gen = generation_backend(doc, verify, backend=backend,
                             authorize_cloud=verify if backend == 'groq' else None)
    registry = guarded_registry(agent.create_tool_registry(store, generate=gen), verify)
    graph = build_multi_agent_graph(store, registry=registry, verify=verify,
        classification_options={'use_ollama': False, 'document_title': doc['name']},
        plan_options={'top_k': 8, 'ocr_limit': agent.MAX_OCR_IMAGES, 'ocr_language': 'fra+eng'},
        generation_options={'num_ctx': 4096, 'num_predict': 512})
    for name, question in CASES:
        if selected and name not in selected:
            continue
        print(json.dumps({'case': name, 'backend': backend, 'event': 'start'}), flush=True)
        started = perf_counter()
        initial = agent.initialize_state(question, doc['document_id'], doc['generation'],
                                         max_iterations=agent.MAX_SEARCHES)
        try:
            state = graph.invoke(initial, config=agent._graph_config(agent.GRAPH_RECURSION_LIMIT))
            answer = state.get('final_result') or {}
            context = state.get('context') or []
            print(json.dumps({'case': name, 'backend': backend, 'result': answer,
                'seconds': round(perf_counter()-started, 2), 'intent': state.get('intent'),
                'evaluation': state.get('evaluation'), 'searches': state.get('iteration'),
                'corrections': state.get('correction_count'),
                'evidence': [{'id': p['id'], 'page': p['page'], 'type': p['type'], 'content': p['content']}
                             for p in (context or state.get('evidence') or [])],
                'rejected_claims': [a['affirmation'] for a in (state.get('validation') or {}).get('affirmations', [])
                                    if not a['passage_retrouvé']],
                'trace': [{k: row[k] for k in ('event', 'outcome', 'exception_type', 'http_status', 'provider_code') if k in row}
                          for row in state.get('trace', []) if row.get('event') in ('retrieve', 'evaluate', 'generate', 'validate')]},
                ensure_ascii=True), flush=True)
        except Exception as error:
            print(json.dumps({'case': name, 'error_type': type(error).__name__,
                              'http_status': getattr(error, 'status_code', None)}), flush=True)
