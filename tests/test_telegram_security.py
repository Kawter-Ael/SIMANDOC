import os
import tempfile
import unittest
from unittest.mock import patch

from core.agents import telegram_auth, telegram_bot


class Api:
    def __init__(self):
        self.sent = []

    def send(self, uid, text):
        self.sent.append((uid, text))

    def call(self, *args, **kwargs):
        return True

    def photo(self, file_id):
        return b'photo'


def message(text='', uid=123, **extra):
    return {'chat': {'id': uid, 'type': 'private'}, 'from': {'id': uid}, 'text': text, **extra}


class TelegramSecurityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {'MAINTIDOC_TELEGRAM_AUTH_DIR': self.directory.name})
        self.env.start()
        self.api = Api()
        self.bot = telegram_bot.Bot(self.api, 123, None)
        self.user = {'id': 1, 'username': 'alice', 'role': 'admin'}
        self.accounts = patch('core.security.authentication.accounts', return_value=[self.user])
        self.audit = patch('core.security.audit.audit_event')
        self.account_mock = self.accounts.start()
        self.audit.start()

    def tearDown(self):
        self.audit.stop()
        self.accounts.stop()
        self.env.stop()
        self.directory.cleanup()

    def login(self):
        code = telegram_auth.issue('alice')
        self.bot.handle(message('/login ' + code))

    def test_pairing_expiry_replay_and_rate_limit(self):
        code = telegram_auth.issue('alice', now=1000)
        self.assertEqual(telegram_auth.consume(123, code, now=1300)[1], 'invalid')
        code = telegram_auth.issue('alice', now=1400)
        self.assertEqual(telegram_auth.consume(123, code, now=1401), ('alice', 'ok'))
        self.assertEqual(telegram_auth.consume(123, code, now=1402)[1], 'invalid')
        for _ in range(4):
            self.assertEqual(telegram_auth.consume(123, 'wrong', now=1403)[1], 'invalid')
        self.assertEqual(telegram_auth.consume(123, 'wrong', now=1404)[1], 'limited')

    def test_allowlist_session_and_logout(self):
        code = telegram_auth.issue('alice')
        self.bot.handle(message('/login ' + code, uid=456))
        self.assertFalse(self.api.sent)
        self.bot.handle(message('/login wrong'))
        self.assertIn('invalide', self.api.sent[-1][1])
        self.bot.handle(message('/login ' + code))
        self.assertEqual(self.bot.backend.username, 'alice')
        self.bot.handle(message('/logout'))
        self.assertIsNone(self.bot.backend)
        self.login()
        self.bot.expires_at = 0
        self.bot.handle(message('/documents'))
        self.assertIn('expirée', self.api.sent[-1][1])

    def test_public_filter_and_role_revocation(self):
        self.login()
        public = {'document_id': 'p', 'name': 'Public', 'governance': {'classification': 'public'}}
        secret = {'document_id': 's', 'name': 'Secret', 'governance': {'classification': 'confidential'}}
        with patch.object(self.bot.backend, 'catalog', return_value=[public, secret]), patch(
                'core.governance.access.get_authorized_documents', return_value=[public, secret]):
            self.assertEqual(self.bot.backend.documents(), [public])
        self.account_mock.return_value = []
        with self.assertRaises(PermissionError):
            self.bot.handle(message('/documents'))

    def test_models_documents_history_and_photo_dispatch(self):
        self.login()
        docs = [{'document_id': 'p', 'name': 'Public'}, {'document_id': 'q', 'name': 'Second'}]
        with patch.object(self.bot.backend, 'documents', return_value=docs), patch.object(
                self.bot.backend, 'verify', return_value=self.user), patch.object(
                self.bot.backend, 'check_model', side_effect=lambda choice, doc: choice), patch.object(
                self.bot.backend, 'ask', return_value='Réponse, page 1') as ask:
            self.bot.handle(message('/documents'))
            self.bot.handle(message('/doc 1'))
            self.bot.handle(message('/model groq'))
            self.bot.handle(message('question'))
            self.bot.last_query = 0
            self.bot.handle(message('suite', photo=[{'file_id': 'x'}]))
            self.assertEqual(ask.call_args.kwargs['history'], [{'role': 'user', 'content': 'question'}])
            self.assertEqual(ask.call_args.args[3], b'photo')
            self.bot.handle(message('/model local'))
            self.bot.handle(message('/doc 2'))
            self.assertEqual(self.bot.history, [])

    def test_only_validated_citations_are_returned(self):
        doc = {'name': 'Manuel'}
        result = {'status': 'answered', 'final_result': {'validation_status': 'valid',
                  'answer': 'Texte', 'citations': [{'id': 'P1', 'page': 3}]}}
        self.assertIn('Page 3 | P1', telegram_bot.format_result(result, doc, 'local'))
        result['final_result']['validation_status'] = 'invalid'
        self.assertNotIn('Texte', telegram_bot.format_result(result, doc, 'local'))


if __name__ == '__main__':
    unittest.main()
