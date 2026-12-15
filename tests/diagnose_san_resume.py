"""Diagnostic CLI local sur le manuel fictif SAN-FC 3000 (aucune réindexation).

Usage: python -X utf8 -B -m tests.diagnose_san_resume --cases procedure figure
"""
import argparse
import json
import os
from time import perf_counter
import unicodedata

# Le diagnostic ne doit pas utiliser de service de génération ou de traces distant.
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'

from core import agent, rag
from core.agents.orchestrator import build_multi_agent_graph
from core.storage.snapshot import open_diagnostic_snapshot
from core.storage.config import ollama_model, ollama_vision_model

DOCUMENT = 'Manuel_SAN_FC_3000_Test_MaintiDoc.pdf'
CASES = {
    'procedure': ('Quelles sont les étapes de la procédure DIAG-FC-02 ?', 5,
                  ('relever', 'consulter', 'examiner', 'comparer', 'valider')),
    'figure': ('Explique la figure FIG-A de la page 2.', 2,
               ('deux fabrics', 'independantes', 'chemins')),
    'ev11': ('Que signifie EV-11 ?', 4, ('chemin fc degrade',)),
    'disques': ('Combien de disques possède le SAN-FC 3000 ?', 1, ('12 disques',)),
}


def normalize(text):
    value = unicodedata.normalize('NFKD', text.casefold())
    return ' '.join(''.join(c for c in value if not unicodedata.combining(c)).split())


def emit(value):
    # ASCII JSON: évite les corruptions PowerShell de caractères accentués.
    print(json.dumps(value, ensure_ascii=True, indent=2), flush=True)


def run(store, doc, graph, key, iterations):
    question, page, terms = CASES[key]
    emit({'case': key, 'question': question, 'event': 'start'})
    initial = agent.initialize_state(question, doc['document_id'], doc['generation'], max_iterations=iterations)
    start = perf_counter()
    # Collecter les événements du graphe réel, y compris ses décisions de validation.
    state = dict(initial)
    last_draft = None
    try:
        for event in graph.stream(initial, config=agent._graph_config(agent.GRAPH_RECURSION_LIMIT), stream_mode='updates'):
            for node, update in event.items():
                state.update(update)
                if node == 'generate' and update.get('response'):
                    last_draft = update['response']
                trace = next((row for row in reversed(update.get('trace', []))
                              if row.get('event') == node and 'duration_ms' in row), {})
                emit({'case': key, 'step': node, 'duration_ms': trace.get('duration_ms'),
                      'outcome': trace.get('outcome'), 'decision': trace.get('decision')})
    except Exception as exc:
        emit({'case': key, 'runtime_error': type(exc).__name__, 'seconds': round(perf_counter()-start, 2)})
        return False
    result = state.get('final_result') or {}
    answer = result.get('answer') or ''
    cited_pages = [citation['page'] for citation in result.get('citations', [])]
    missing_terms = [term for term in terms if normalize(term) not in normalize(answer)]
    context = state.get('context') or []
    visual_context = any(item['type'] == 'image' and item['page'] == page for item in context)
    report = {
        'case': key, 'question': question, 'expected_page': page, 'final_result': result,
        'seconds': round(perf_counter()-start, 2), 'searches': state.get('iteration'),
        'corrections': state.get('correction_count'), 'evaluation': state.get('evaluation'),
        'context': [{'id': e['id'], 'page': e['page'], 'type': e['type'], 'content': e['content'][:1600]}
                    for e in context],
        'validation': state.get('validation'),
        'last_validation_history': (state.get('validation_history') or [None])[-1],
        'last_generated_draft_if_refused': last_draft if result.get('status') != 'answered' else None,
        'checks': {'answered': result.get('status') == 'answered',
                   'valid': result.get('validation_status') == 'valid',
                   'expected_page_cited': page in cited_pages,
                   'missing_expected_terms': missing_terms,
                   'image_on_expected_page_in_context': visual_context if key == 'figure' else None},
        'errors': state.get('errors'),
    }
    report['passed_lexical_checks'] = (report['checks']['answered'] and report['checks']['valid']
                                       and report['checks']['expected_page_cited'] and not missing_terms
                                       and (key != 'figure' or visual_context))
    emit(report)
    return report['passed_lexical_checks']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=['procedure', 'figure'])
    parser.add_argument('--iterations', type=int, choices=range(1, agent.MAX_SEARCHES + 1), default=agent.MAX_SEARCHES)
    args = parser.parse_args()
    model, visual = ollama_model(), ollama_vision_model()
    capabilities = {}
    for name in dict.fromkeys(filter(None, (model, visual))):
        try:
            capabilities[name] = {'vision': rag.vision_available(name)}
        except Exception as exc:
            capabilities[name] = {'check_error': type(exc).__name__}
    emit({'event': 'configuration', 'text_model': model, 'visual_model': visual or None,
          'capabilities': capabilities, 'diagnostic_backend': 'Ollama local',
          'ui_backend_setting': os.getenv('MAINTIDOC_MODEL_BACKEND', 'ollama'),
          'max_iterations': args.iterations,
          'image_bytes_enabled_by_config': bool(visual),
          'note': 'Le contrôle des termes attendus est indicatif, pas une évaluation sémantique exhaustive.'})
    with open_diagnostic_snapshot() as store:
        matches = [doc for doc in store.documents() if doc.get('name') == DOCUMENT]
        if len(matches) != 1:
            emit({'error': 'Manuel fictif attendu absent ou dupliqué', 'expected': DOCUMENT})
            return 2
        doc = matches[0]
        graph = build_multi_agent_graph(store, model=model)
        results = {key: run(store, doc, graph, key, args.iterations) for key in args.cases}
    emit({'event': 'summary', 'results': results})
    return 0 if all(results.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
