"""Vérification des deux modes directs sans enregistrer les réponses brutes."""
import json
from core.agents.direct import direct_answer
from core.security.authentication import accounts
from core.security.authorization import require_permission

principal = next(u for u in accounts() if u['role'] == 'admin')
def verify():
    require_permission(principal, 'rag:query')
    require_permission(principal, 'diagnostics:run')

for choice in ('local', 'groq'):
    try:
        result = direct_answer('Quelle est la différence entre SAN et NAS ?', choice,
                               user=principal, verify=verify, public_confirmed=True)
        print(json.dumps({'backend': choice, 'model': result['model'], 'nonempty': bool(result['answer']),
                          'seconds': round(result['seconds'], 2)}), flush=True)
    except Exception as error:
        print(json.dumps({'backend': choice, 'error': type(error).__name__,
                          'http_status': getattr(error, 'status_code', None)}), flush=True)
