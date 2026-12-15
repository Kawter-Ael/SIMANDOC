"""Private-chat Telegram adapter; reuses MaintiDoc's guarded RAG, public PDFs only."""
import json
import re
import os
import sys
import time
import signal
import traceback
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from urllib.parse import quote

MAX_PHOTO = 10 * 1024**2
LOCK = Path('/tmp/maintidoc-telegram.lock')

class TelegramError(RuntimeError):
    pass

class SessionExpired(PermissionError):
    pass

class ModelUnavailable(RuntimeError):
    pass

class Telegram:
    def __init__(self, token):
        if not re.fullmatch(r'[0-9]+:[A-Za-z0-9_-]+', token):
            raise ValueError('Token Telegram invalide.')
        self.token = token

    def call(self, method, **values):
        request = Request('https://api.telegram.org/bot' + self.token + '/' + method,
                          data=json.dumps(values).encode(), headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=45) as response:
                obj = json.load(response)
        except HTTPError as error:
            raise TelegramError('HTTP ' + str(error.code)) from None
        except (OSError, ValueError):
            raise TelegramError('Connexion Telegram indisponible.') from None
        if not obj.get('ok'):
            raise TelegramError('Requete Telegram refusee.')
        return obj['result']

    def send(self, chat, text):
        # Conservative length below Telegram's 4096 UTF-16 units.
        for start in range(0, len(text), 1800):
            self.call('sendMessage', chat_id=chat, text=text[start:start+1800])

    def photo(self, file_id):
        info = self.call('getFile', file_id=file_id)
        if info.get('file_size', 0) > MAX_PHOTO:
            raise ValueError('Image trop grande.')
        path = info['file_path']
        if not isinstance(path, str) or not re.fullmatch(r'[A-Za-z0-9_./-]+', path) or '..' in path.split('/'):
            raise ValueError('Chemin image invalide.')
        try:
            with urlopen('https://api.telegram.org/file/bot' + self.token + '/' + quote(path), timeout=30) as response:
                raw = response.read(MAX_PHOTO + 1)
        except OSError:
            raise TelegramError('Image indisponible.') from None
        if len(raw) > MAX_PHOTO:
            raise ValueError('Image trop grande.')
        return raw

class MaintiDoc:
    def __init__(self, username, session_check=None):
        self.username = username
        self.session_check = session_check

    def principal(self):
        from core.security.authentication import accounts
        from core.security.authorization import has_permission
        if self.session_check:
            self.session_check()
        users = accounts(self.username)
        if len(users) != 1 or not has_permission(users[0], 'rag:query'):
            raise PermissionError('Compte MaintiDoc non autorise.')
        return users[0]

    def catalog(self):
        from core.storage.config import data_root
        try:
            raw = (data_root() / 'documents.json').read_bytes()
        except FileNotFoundError:
            return []
        return list(json.loads(raw)['documents'].values())

    def documents(self):
        from core.governance.access import get_authorized_documents
        return sorted((d for d in get_authorized_documents(self.principal(), self.catalog())
                       if (d.get('governance') or {}).get('classification') == 'public'),
                      key=lambda d: (d['name'], d['document_id']))

    def verify(self, doc):
        from core.governance.access import verify_document_policy
        user = self.principal()
        current = next((d for d in self.catalog() if d['document_id'] == doc['document_id']
                        and d['generation'] == doc['generation']), None)
        if current is None or (doc.get('governance') or {}).get('classification') != 'public':
            raise PermissionError('Document non autorise sur Telegram.')
        verify_document_policy(user, current, doc['governance'])
        return user

    def check_model(self, choice, doc):
        from core.agents.providers import model_name, provider_settings
        from core.security.authorization import has_permission
        user = self.verify(doc)
        if choice == 'groq' and not has_permission(user, 'diagnostics:run'):
            raise PermissionError('Groq non autorise.')
        if choice == 'groq' and not provider_settings().groq_ready:
            raise ModelUnavailable('Groq non configure.')
        return model_name(choice)

    def ask(self, doc, choice, question, photo=None, history=None):
        from core import agent
        from core.agents.models import generation_backend
        from core.agents.orchestrator import build_multi_agent_graph
        from core.agents.photo import inspect_photo, photo_question
        from core.governance.access import guarded_registry
        from core.security import guard_question, validate_question
        from core.security.audit import audit_event
        from core.storage.snapshot import open_diagnostic_snapshot
        user = self.verify(doc)
        model = self.check_model(choice, doc)
        def verify():
            return self.verify(doc)
        def cloud():
            if self.check_model(choice, doc) != model:
                raise PermissionError('Modele modifie.')
        status = 'error'
        try:
            if question:
                question = guard_question(validate_question(question))
            with open_diagnostic_snapshot() as store:
                report = None
                if photo is not None:
                    report = inspect_photo(photo, store, doc, verify)
                    question = photo_question(question, report)
                    if not question:
                        verify()
                        status = 'success'
                        return 'Photo recue. Aucun identifiant confirme par le corpus. Precisez le code, le modele ou le symptome.'
                question = guard_question(validate_question(question))
                state = agent.initialize_state(question, doc['document_id'], doc['generation'],
                                               history=[] if choice == 'groq' else history or [])
                if report:
                    state['photo_pages'] = list(dict.fromkeys(row['page'] for row in report['matches']))[:3]
                registry = guarded_registry(agent.create_tool_registry(store,
                    model=model if choice == 'local' else None,
                    generate=generation_backend(doc, verify, backend='groq' if choice == 'groq' else 'ollama',
                                                authorize_cloud=cloud if choice == 'groq' else None)), verify)
                graph = build_multi_agent_graph(store, registry=registry, verify=verify,
                    classification_options={'use_ollama': False, 'document_title': doc['name']},
                    plan_options={'top_k': 8, 'ocr_limit': agent.DEFAULT_OCR_LIMIT, 'ocr_language': 'fra+eng'},
                    generation_options={'num_ctx': 4096, 'num_predict': 512})
                result = agent.invoke_agent(graph, state)
            verify()
            if choice == 'groq':
                cloud()
            status = 'error' if result['status'] == 'technical_error' else 'success'
            if status == 'error':
                diagnostics = [{k: row[k] for k in ('event', 'agent', 'exception_type', 'http_status', 'provider_code', 'outcome')
                                if k in row} for row in result.get('trace', [])
                               if row.get('exception_type') or row.get('event') == 'runtime_error']
                print('RAG technical_error: ' + json.dumps(diagnostics, ensure_ascii=True), flush=True)
            reply = format_result(result, doc, model)
            if report:
                reply = 'Indices photo (hypotheses, non diagnostic) : ' + (', '.join(report['codes']).upper() or 'aucun code confirme') + '\n\n' + reply
                if report.get('warnings'):
                    reply = '\n'.join(report['warnings']) + '\n' + reply
            return reply
        except PermissionError:
            status = 'denied'
            raise
        finally:
            audit_event('rag_query', status, user=user, document_id=doc['document_id'])


def format_result(result, doc, model):
    final = result.get('final_result') or {}
    if (result.get('status') == 'answered' and final.get('validation_status') == 'valid'
            and final.get('answer') and final.get('citations')):
        refs = '\n'.join('Page ' + str(c['page']) + ' | ' + c['id'] for c in final['citations'])
        uncertainties = final.get('uncertainties', [])
        note = '\nIncertitudes : ' + '; '.join(uncertainties) if uncertainties else ''
        return final['answer'] + note + '\n\nSource : ' + doc['name'] + '\n' + refs + '\nModele : ' + model
    if result.get('status') == 'technical_error':
        events = result.get('trace', [])
        if any(row.get('http_status') == 429 for row in events):
            return 'Quota du fournisseur dépassé ou limite de débit atteinte. Réessayez plus tard.'
        if any(row.get('event') == 'generate' and row.get('outcome') == 'technical_error' for row in events):
            return 'Modèle indisponible. Vérifiez le service et sa configuration.'
        if any(row.get('event') == 'retrieve' and row.get('outcome') == 'technical_error' for row in events):
            return 'Recherche documentaire indisponible. Vérifiez Qdrant et le stockage.'
    return (final.get('clarification_question') if result.get('status') == 'needs_clarification' else None) or {
        'insufficient_evidence': 'Preuves insuffisantes. Precisez la question ou choisissez un autre document.',
        'technical_error': 'Erreur technique. Consultez les diagnostics MaintiDoc.',
        'out_of_domain': 'Question hors domaine SAN.',
        'generation_changed': 'Document modifie. Relancez la demande.'
    }.get(result.get('status'), 'Aucune reponse documentaire validee.')

class Bot:
    def __init__(self, api, allowed, backend):
        self.api, self.allowed, self.backend = api, allowed, backend
        self.expires_at = 0
        self.choice = 'local'
        self.selected = None
        self.listed = []
        self.last_query = 0
        self.history = []

    def _session_check(self):
        if time.monotonic() >= self.expires_at:
            raise SessionExpired('Session expiree.')

    def _clear(self):
        self.expires_at = 0
        self.backend = None
        self.choice, self.selected, self.listed, self.history = 'local', None, [], []

    def handle(self, msg):
        chat = msg.get('chat', {})
        sender = msg.get('from', {})
        if chat.get('type') != 'private' or sender.get('is_bot') or sender.get('id') != chat.get('id'):
            return
        uid = chat.get('id')
        if type(uid) is not int:
            return
        text = (msg.get('text') or msg.get('caption') or '').strip()
        if text == '/id' and not msg.get('photo'):
            self.api.send(uid, f'Votre identifiant Telegram : {uid}')
            return
        if not self.allowed or uid != self.allowed:
            from core.security.audit import audit_event
            audit_event('access_denied', 'denied', tool='telegram')
            return
        if text in ('/start', '/help'):
            self.api.send(uid, 'MaintiDoc SAN — documents publics uniquement.\n'
                          'Dans Streamlit, générez un code dans « Associer Telegram », puis envoyez /login CODE.\n'
                          '/logout : déconnexion · /documents : liste · /doc N : choisir\n'
                          '/model local ou /model groq · /reset : nouvelle conversation\n'
                          'Envoyez une question ou une photo. Ne transmettez aucun secret à Telegram.')
            return
        if text == '/login':
            self.api.send(uid, 'Générez un code dans Streamlit, puis envoyez /login CODE. Ne transmettez jamais votre mot de passe.')
            return
        if text.startswith('/login '):
            from core.agents.telegram_auth import consume, SESSION_SECONDS
            from core.security.audit import audit_event
            code = text.split(maxsplit=1)[1]
            if msg.get('message_id'):
                try:
                    self.api.call('deleteMessage', chat_id=uid, message_id=msg['message_id'])
                except TelegramError:
                    pass
            username, outcome = consume(uid, code)
            if not username:
                audit_event('login', 'denied', tool='telegram')
                self.api.send(uid, 'Trop de tentatives. Réessayez plus tard.' if outcome == 'limited' else 'Code invalide ou expiré.')
                return
            self._clear()
            self.expires_at = time.monotonic() + SESSION_SECONDS
            self.backend = MaintiDoc(username, self._session_check)
            try:
                user = self.backend.principal()
            except PermissionError:
                self._clear()
                audit_event('login', 'denied', tool='telegram')
                self.api.send(uid, 'Compte MaintiDoc non autorisé.')
                return
            audit_event('login', 'success', user=user, tool='telegram')
            self.api.send(uid, 'Compte associé. Session valable 30 minutes. /documents')
            return
        if text == '/logout':
            from core.security.audit import audit_event
            user = None
            try:
                if self.backend:
                    user = self.backend.principal()
            except PermissionError:
                pass
            self._clear()
            audit_event('logout', 'success', user=user, tool='telegram')
            self.api.send(uid, 'Session déconnectée.')
            return
        if not self.backend:
            self.api.send(uid, 'Connectez-vous avec /login et un code obtenu dans Streamlit.')
            return
        if time.monotonic() >= self.expires_at:
            self._clear()
            self.api.send(uid, 'Session expirée. Générez un nouveau code et utilisez /login.')
            return
        # Revalidate mapped MaintiDoc account, including revocation, on every message.
        self.backend.principal()
        if text == '/reset':
            self.history = []
            self.api.send(uid, 'Session reinitialisee.')
            return
        if text == '/documents':
            self.listed = self.backend.documents()
            self.api.send(uid, '\n'.join(f'{i}. {d["name"]}' for i, d in enumerate(self.listed, 1)) or 'Aucun document public autorise.')
            return
        if text.startswith('/doc '):
            try:
                n = int(text.split()[1])
                if n < 1: raise ValueError
                doc = self.listed[n-1]
                self.backend.verify(doc)
            except (ValueError, IndexError):
                self.api.send(uid, 'Utilisez /documents puis /doc N.'); return
            self.selected = doc['document_id']
            self.history = []
            self.api.send(uid, 'Document : ' + doc['name']); return
        from core.agents.conversation import smalltalk_reply
        if not msg.get('photo') and not msg.get('document') and not text.startswith('/'):
            reply = smalltalk_reply(text)
            if reply is not None:
                self.api.send(uid, reply)
                return
        docs = self.backend.documents()
        if not docs:
            self.api.send(uid, 'Aucun document public autorisé.'); return
        doc = next((d for d in docs if d['document_id'] == self.selected), None)
        if self.selected and doc is None:
            self.selected = None
            self.history = []
            self.api.send(uid, 'Document non autorisé ou devenu inaccessible. Utilisez /documents.'); return
        if doc is None and self.selected is None and len(docs) == 1:
            doc = docs[0]
        if doc is None:
            self.api.send(uid, 'Selectionnez un document public avec /documents puis /doc N.'); return
        if text.startswith('/model '):
            choice = text.split(maxsplit=1)[1]
            if choice not in ('local', 'groq'):
                self.api.send(uid, 'Choisissez /model local ou /model groq.'); return
            model = self.backend.check_model(choice, doc)
            self.choice = choice
            self.history = []
            suffix = ' Questions et preuves publiques seront transmises à Groq.' if choice == 'groq' else ''
            self.api.send(uid, 'Modele : ' + model + suffix); return
        if text.startswith('/'):
            self.api.send(uid, 'Commande inconnue. /help'); return
        photos = msg.get('photo') or []
        attachment = msg.get('document') or {}
        file = photos[-1] if photos else attachment if attachment.get('mime_type') in ('image/png', 'image/jpeg') else None
        if not text and not file:
            self.api.send(uid, 'Envoyez une question ou une photo PNG/JPEG.'); return
        if time.monotonic() - self.last_query < 3:
            self.api.send(uid, 'Patientez quelques secondes.'); return
        self.last_query = time.monotonic()
        self.backend.verify(doc)
        if file and file.get('file_size', 0) > MAX_PHOTO:
            self.api.send(uid, 'Image limitee a 10 Mo.'); return
        self.api.send(uid, 'Recherche documentaire en cours...')
        raw = self.api.photo(file['file_id']) if file else None
        answer = self.backend.ask(doc, self.choice, text, raw, history=self.history)
        self.backend.verify(doc)
        if self.choice == 'groq': self.backend.check_model(self.choice, doc)
        if text:
            self.history = (self.history + [{'role': 'user', 'content': text}])[-3:]
        self.api.send(uid, answer)

    def poll(self):
        offset = None
        while True:
            try:
                params = {'timeout': 25, 'limit': 10, 'allowed_updates': ['message']}
                if offset is not None: params['offset'] = offset
                updates = self.api.call('getUpdates', **params)
                for update in updates:
                    offset = update['update_id'] + 1
                    msg = update.get('message', {})
                    # Refuse stale questions; prevent old queries on startup.
                    if msg.get('date', 0) < time.time() - 300: continue
                    try:
                        self.handle(msg)
                    except Exception as error:
                        # Stack locations and exception classes only: no message, URL, prompt or token.
                        frames = traceback.extract_tb(error.__traceback__)
                        locations = ' > '.join(Path(f.filename).name + ':' + str(f.lineno) + ':' + f.name for f in frames)
                        print('Traitement interrompu : ' + type(error).__name__ + ' [' + locations + ']', flush=True)
                        if (self.allowed and msg.get('chat', {}).get('type') == 'private'
                                and msg.get('chat', {}).get('id') == self.allowed
                                and msg.get('from', {}).get('id') == self.allowed):
                            from core.governance import GovernanceError
                            if isinstance(error, SessionExpired):
                                self._clear()
                                message = 'Session expirée. Utilisez /login.'
                            elif isinstance(error, GovernanceError):
                                message = 'Document non autorisé ou politique modifiée.'
                            elif isinstance(error, PermissionError):
                                message = 'Compte ou opération non autorisé.'
                            elif isinstance(error, ModelUnavailable):
                                message = 'Modèle indisponible ou non configuré.'
                            elif getattr(error, 'status_code', None) == 429:
                                message = 'Quota ou limite de débit du fournisseur atteint. Réessayez plus tard.'
                            elif type(error).__module__.startswith('qdrant_client'):
                                message = 'Qdrant indisponible. Vérifiez le service documentaire.'
                            else:
                                message = 'Erreur technique interne. Consultez les journaux du bot.'
                            try: self.api.send(self.allowed, message)
                            except TelegramError: pass
            except TelegramError as error:
                print(str(error), flush=True)
                time.sleep(10)


def main():
    import fcntl
    with LOCK.open('a+') as lock:
        if '--stop' in sys.argv:
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.seek(0)
                pid = int(lock.read().strip())
                if b'core.agents.telegram_bot' in Path(f'/proc/{pid}/cmdline').read_bytes():
                    os.kill(pid, signal.SIGTERM)
                    print('Arret demande.')
            else: print('Bot deja arrete.')
            return
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Un bot est deja actif.') from None
        lock.seek(0); lock.truncate(); lock.write(str(os.getpid())); lock.flush()
        config = json.loads(sys.stdin.readline())
        api = Telegram(config['token'])
        allowed = int(config.get('allowed_id') or 0)
        if allowed < 0:
            raise ValueError('Identifiant Telegram invalide.')
        me = api.call('getMe')
        if api.call('getWebhookInfo').get('url'):
            raise RuntimeError('Webhook actif : retirez-le avant le polling.')
        print('Bot connecte : @' + me['username'] + (' (RAG public)' if allowed else ' (configuration /id uniquement)'), flush=True)
        Bot(api, allowed, None).poll()

if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: pass
    except Exception as error:
        # Never print URLs, tokens, question text or raw exceptions.
        print('Demarrage impossible : ' + type(error).__name__, file=sys.stderr)
        sys.exit(1)
