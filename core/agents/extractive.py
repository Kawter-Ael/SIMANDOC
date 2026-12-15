"""Conservative, explicitly labelled documentary definition fallback.

This module never publishes a response or accesses the store. The caller must
run the normal guarded validate_answer tool before returning a candidate.
"""
import unicodedata

from core import rag
from core.retrieval.search import definition_request, definition_rows, technical_codes, question_bank
from core.security import inspect_evidence

NOTE = "Extrait documentaire validé : réponse extraite des preuves, et non générée par le modèle."


def literal_definition(question, evidence):
    lookup = definition_request(question)
    if not lookup:
        return None
    target, scope = lookup
    safe, _ = inspect_evidence(evidence)
    # Only authoritative text/table rows, not OCR or image placeholders.
    safe = [p for p in safe if p.get('type') in ('texte', 'tableau') and not question_bank(p['content'])]
    candidates = []
    for proof in safe:
        for row in definition_rows(proof['content'], target, proof['type']):
            # A named equipment must be present on the same source page.
            # A separate page or the question itself is not sufficient.
            scope_proofs = [p for p in safe if p['page'] == proof['page']
                            and scope in technical_codes(p['content'])] if scope else []
            if scope and not scope_proofs:
                continue
            citations = [{'id': proof['id'], 'page': proof['page']}]
            if scope_proofs and scope_proofs[0]['id'] != proof['id']:
                citations.append({'id': scope_proofs[0]['id'], 'page': scope_proofs[0]['page']})
            response = {'status': 'answered', 'answer': row['answer'],
                        'citations': citations, 'uncertainties': [NOTE]}
            meaning = ''.join(c for c in unicodedata.normalize('NFKD', row['meaning'].casefold())
                              if not unicodedata.combining(c) and not c.isspace()).rstrip('.')
            candidates.append((meaning, response))
    # Refuse ambiguity instead of picking the most convenient row.
    if not candidates or len({meaning for meaning, _ in candidates}) != 1:
        return None
    for _, response in candidates:
        claims = rag.verify_answer_passages(response, safe)
        citations = rag.validate_citations(response, safe)
        if claims and all(support is not None for _, support in claims) and citations and all(ok for _, ok in citations):
            return response
    return None
