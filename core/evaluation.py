"""Mesures reproductibles, sans dépendances ML ni accès aux documents privés."""
from collections import Counter
from math import log2
from statistics import mean
import json
import re
import unicodedata


def ranking_metrics(expected, ranked):
    expected = set(expected)
    if not expected:
        raise ValueError('Aucune preuve annotée.')
    # Garder le rang réel : une répétition ne donne jamais un second gain.
    seen = set()
    positions = []
    for i, item in enumerate(ranked[:10], 1):
        if item in expected and item not in seen:
            positions.append(i)
        seen.add(item)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(5, len(expected)) + 1))
    return {'Recall@5': sum(i <= 5 for i in positions) / len(expected),
            'nDCG@5': sum(1 / log2(i + 1) for i in positions if i <= 5) / ideal,
            'MRR@10': 1 / positions[0] if positions else 0.0}


def clean(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).strip()


def token_f1(a, b):
    a, b = (Counter(re.findall(r'\w+', s.casefold())) for s in (a, b))
    total = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / total if total else 1.0


METRICS = ('json_valid', 'status_correct', 'citations_valid', 'reference_f1', 'answer_f1', 'exact_match')


def score_prediction(raw, reference):
    """Recalculer les six mesures du notebook, sans juger la vérité sémantique."""
    try:
        pred = json.loads(raw) if isinstance(raw, str) else None
    except (ValueError, TypeError):
        pred = None
    if not isinstance(pred, dict) or not isinstance(pred.get('status'), str) or not isinstance(pred.get('answer'), str) or not isinstance(pred.get('citations'), list) or not isinstance(pred.get('uncertainties'), list):
        return dict.fromkeys(METRICS, 0)
    gold = reference['expected']
    citations = pred['citations']
    def refs(items):
        return {(str(c.get('evidence_id', '')), str(c.get('page', ''))) for c in items if isinstance(c, dict)}
    p, g = refs(citations), refs(gold['citations'])
    valid = all(isinstance(c, dict) and isinstance(c.get('excerpt'), str) and bool(clean(c['excerpt'])) and any(v['id'] == c.get('evidence_id') and v['page'] == c.get('page') and clean(c['excerpt']) in clean(v['text']) for v in reference['evidence']) for c in citations)
    return {'json_valid': 1, 'status_correct': int(pred['status'] == gold['status']),
            'citations_valid': int(valid and bool(citations) == bool(gold['citations'])),
            'reference_f1': 2 * len(p & g) / (len(p) + len(g)) if p or g else 1.0,
            'answer_f1': token_f1(pred['answer'], gold['answer']),
            'exact_match': int(clean(pred['answer']).casefold() == clean(gold['answer']).casefold())}


def read_jsonl(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def paired_report(reference, before, after):
    """Refuser les jeux incomplets, doublons et références différentes."""
    def index(rows):
        out = {}
        for row in rows:
            key = (row['document'], row['question'])
            if key in out:
                raise ValueError('Question dupliquée.')
            out[key] = row
        return out
    ref, base, tuned = map(index, (reference, before, after))
    if not ref or ref.keys() != base.keys() or ref.keys() != tuned.keys():
        raise ValueError('Les deux résultats doivent couvrir exactement le jeu de test réservé.')
    rows = []
    for key, gold in ref.items():
        b, a = base[key], tuned[key]
        if any(x.get('expected') != gold['expected'] or x.get('kind') != gold['kind'] or not isinstance(x.get('prediction'), str) for x in (b, a)):
            raise ValueError('Référence ou prédiction incompatible avec le jeu de test.')
        row = {'document': key[0], 'question': key[1], 'kind': gold['kind'], 'expected_status': gold['expected']['status']}
        for label, result in (('avant', b), ('apres', a)):
            row.update({f'{m}_{label}': v for m, v in score_prediction(result['prediction'], gold).items()})
        rows.append(row)
    summary = []
    for group in ['ensemble', *sorted({r['kind'] for r in rows})]:
        subset = rows if group == 'ensemble' else [r for r in rows if r['kind'] == group]
        for metric in METRICS:
            b, a = (mean(r[f'{metric}_{label}'] for r in subset) for label in ('avant', 'apres'))
            summary.append({'groupe': group, 'n': len(subset), 'metrique': metric, 'avant': b, 'apres': a, 'delta': a-b})
    return {'n': len(rows), 'summary': summary, 'rows': rows}


EXPECTED_STATUS = {'answer': 'answered', 'clarify': 'needs_clarification', 'out_of_domain': 'out_of_domain', 'abstain': 'insufficient_evidence'}


def agent_case(item, final, seconds):
    """Ne pas confondre conformité du statut et exactitude de la réponse."""
    status = final.get('status', 'technical_error')
    answer = final.get('answer') or ''
    expected = EXPECTED_STATUS[item['behavior']]
    anchors = item.get('anchors', [])
    citations = final.get('citations') or []
    ids = sorted({c['id'] for c in citations if isinstance(c, dict) and isinstance(c.get('id'), str)})
    return {'Question': item['id'], 'Intention': item['intent'], 'Statut attendu': expected,
            'Statut obtenu': status, 'Statut correct': int(status == expected),
            'Validation': final.get('validation_status'), 'Raison arrêt': final.get('stop_reason'),
            'Durée (s)': round(seconds, 2), 'Réponse attendue': item.get('reference'),
            'Réponse obtenue': answer, 'Clarification': final.get('clarification_question'),
            'Ancres retrouvées': sum(clean(x).casefold() in clean(answer).casefold() for x in anchors) / len(anchors) if anchors else None,
            'Citations': ', '.join(ids), 'Preuves annotées': ', '.join(item['evidence']),
            'Exactitude humaine (0/1)': None}
