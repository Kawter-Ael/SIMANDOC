"""Statistiques opérationnelles agrégées, sans données d'identité ni texte libre."""
import json
from collections import Counter
from pathlib import Path

EVENTS = frozenset({'login', 'logout', 'rag_query', 'mcp_call', 'document_index',
                    'document_delete', 'access_denied', 'prompt_injection', 'token_created',
                    'token_revoked', 'technical_error', 'document_read', 'classification_changed',
                    'owner_changed', 'retention_changed'})
STATUSES = frozenset({'success', 'denied', 'error'})


def audit_summary(path, *, max_bytes=65536):
    """Lire seulement la fin du journal courant, sans exposer les événements bruts."""
    counts, events = Counter(), Counter()
    with Path(path).open('rb') as journal:
        end = journal.seek(0, 2)
        start = max(0, end - max_bytes)
        if start:
            journal.seek(start - 1)
            if journal.read(1) != b'\n':
                journal.readline(max_bytes)
        else:
            journal.seek(0)
        lines = journal.read(max_bytes).splitlines()
    for line in lines:
        try:
            obj = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(obj, dict):
            continue
        event, status = obj.get('event'), obj.get('status')
        if not isinstance(event, str) or not isinstance(status, str) or event not in EVENTS or status not in STATUSES:
            continue
        events[event] += 1
        counts[status] += 1
    return {'scope': 'current_audit_tail', 'n': sum(counts.values()),
            'statuses': {s: counts[s] for s in sorted(STATUSES)},
            'events': dict(sorted(events.items()))}
