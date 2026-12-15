"""Diagnostic local du graphe sur le manuel public, sans sortie de preuves brutes."""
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

QUESTION = 'Que signifie le code EV-11, quel est son niveau d’alerte et quelle est la procédure de diagnostic associée ?'
original = agent._node_error
def error_report(state, node, start, error, **updates):
    chain = []
    while error is not None:
        body = getattr(error, 'body', None)
        details = body.get('error', body) if isinstance(body, dict) else {}
        chain.append({'type': type(error).__name__, 'http_status': getattr(error, 'status_code', None),
                      'provider_code': details.get('code') if isinstance(details, dict) else None,
                      'provider_type': details.get('type') if isinstance(details, dict) else None})
        error = error.__cause__
    print(json.dumps({'node_error': node, 'chain': chain}), flush=True)
    return original(state, node, start, updates.pop('_error', None) or saved_error[0], **updates)

# Capture the original exception without displaying its message or model output.
def instrument(state, node, start, error, **updates):
    saved_error[:] = [error]
    return error_report(state, node, start, error, **updates)
saved_error = []
agent._node_error = instrument
with open_diagnostic_snapshot() as store:
    raw = next(d for d in store.documents() if d['name'] == 'Manuel_SAN_FC_3000_Test_MaintiDoc.pdf')
    doc = enrich_document(raw)
    principal = next(u for u in accounts() if u['role'] == 'admin')
    def verify():
        require_permission(principal, 'rag:query')
        require_permission(principal, 'diagnostics:run')
        return verify_document_policy(principal, raw, doc['governance'])
    verify()
    backend = os.getenv('DIAG_BACKEND', 'groq')
    generator = generation_backend(doc, verify, backend=backend,
                                   authorize_cloud=verify if backend == 'groq' else None)
    registry = guarded_registry(agent.create_tool_registry(store, generate=generator), verify)
    graph = build_multi_agent_graph(store, registry=registry, verify=verify,
          classification_options={'use_ollama': False, 'document_title': doc['name']},
          plan_options={'top_k': 8, 'ocr_limit': agent.MAX_OCR_IMAGES, 'ocr_language': 'fra+eng'},
          generation_options={'num_ctx': 4096, 'num_predict': 512})
    state = agent.initialize_state(QUESTION, doc['document_id'], doc['generation'], max_iterations=agent.MAX_SEARCHES)
    for event in graph.stream(state, config=agent._graph_config(agent.GRAPH_RECURSION_LIMIT), stream_mode='updates'):
        for node, update in event.items():
            state.update(update)
            trace = next((x for x in reversed(update.get('trace', [])) if x.get('event') == node), {})
            print(json.dumps({'node': node, 'outcome': trace.get('outcome'), 'duration_ms': trace.get('duration_ms'),
                              'context_types': [x['type'] for x in state.get('context', [])]}), flush=True)
            if node == 'context':
                print(json.dumps({'public_table_evidence': [x['content'] for x in state.get('context', [])
                                                           if x['id'] == 'P04-TAB01']}, ensure_ascii=True), flush=True)
            if node == 'validate':
                report = state.get('validation') or {}
                print(json.dumps({'source_ok': report.get('source_vérifiée'),
                                  'citations_valid': [x['valide'] for x in report.get('citations', [])],
                                  'passages_found': [x['passage_retrouvé'] for x in report.get('affirmations', [])],
                                  'context_ids': [(x['id'], x['page']) for x in state.get('context', [])],
                                  'cited_ids': (state.get('response') or {}).get('citations'),
                                  'answer_status': (state.get('response') or {}).get('status')}), flush=True)
    print(json.dumps({'final_result': state.get('final_result'), 'validation_status': state.get('validation_status')}, ensure_ascii=True), flush=True)
