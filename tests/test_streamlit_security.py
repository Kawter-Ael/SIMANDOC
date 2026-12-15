"""Vérifier les parcours Streamlit avec un catalogue et des comptes isolés."""

from contextlib import nullcontext
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from core.security import streamlit_auth as auth
from core.security.authentication import accounts, create_user
from core.governance import metadata
from ui.auth_ui import SESSION_KEY

ROOT = Path(__file__).resolve().parents[1]


def as_admin(app):
    """Préauthentifier les tests de régression ciblant les vues administrateur."""
    app.session_state[SESSION_KEY] = auth.AuthenticatedSession('admin-test', 'admin', monotonic() + 120)
    return app


class StreamlitSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        cls.enterClassContext(patch.dict(os.environ, MAINTIDOC_USERS_DB=str(Path(directory) / 'users.db')))
        cls.enterClassContext(patch.object(metadata, 'DB_PATH', Path(directory) / 'governance.db'))
        cls.password = 'Mot de passe de test isolé'
        create_user('admin-test', cls.password, 'admin')
        create_user('tech-test', cls.password, 'technicien')

    def setUp(self):
        self.addCleanup(auth._attempts.clear)
        self.enterContext(patch('ui.agent_ui._catalog', return_value=[]))

    def app(self, route=''):
        """Ouvrir le point d'entrée réel, éventuellement sur un lien direct."""
        app = AppTest.from_file(str(ROOT / 'app_storage.py'), default_timeout=30)
        if route:
            app._page_hash = calc_hash(route)
        return app.run()

    def login(self, app, name, password=None):
        """Soumettre le formulaire sans placer les identifiants dans les URL."""
        app.text_input[0].set_value(name)
        app.text_input[1].set_value(password if password is not None else self.password)
        next(button for button in app.button if button.label == 'Se connecter').click().run()
        self.assertFalse(app.exception)

    def test_admin_login_and_logout_clears_state(self):
        app = self.app()
        self.login(app, 'admin-test')
        self.assertEqual(app.title[0].value, 'Assistant documentaire')
        self.assertTrue(app.session_state[SESSION_KEY].allows('documents:index'))
        app.session_state['agent_execution'] = {'test': 'contenu privé'}
        app.button(key='maintidoc_logout').click().run()
        self.assertEqual(app.title[0].value, 'MaintiDoc SAN')
        self.assertNotIn(SESSION_KEY, app.session_state)
        self.assertNotIn('agent_execution', app.session_state)

    def test_technician_reads_active_documents_without_management(self):
        app = self.app()
        self.login(app, 'tech-test')
        session = app.session_state[SESSION_KEY]
        self.assertTrue(session.allows('rag:query'))
        self.assertTrue(session.allows('documents:read'))
        for permission in ('documents:index', 'documents:manage', 'diagnostics:run', 'users:manage'):
            self.assertFalse(session.allows(permission))
        admin = accounts('admin-test')[0]
        metadata.set_document_metadata(admin, 'doc', 'internal', admin['id'])
        store = Mock()
        store.documents.return_value = [{
            'document_id': 'doc', 'name': 'Manuel', 'status': 'indexed', 'generation': 'gen',
            'counts': {'text': 1, 'images': 0}, 'sha256': '123',
        }]
        store.snapshot.side_effect = nullcontext
        store.load.return_value = ([{'id': 'T1', 'page': 1, 'type': 'texte', 'text': 'Extrait autorisé'}], [], [])
        with patch('ui.storage_management_ui.render_local_storage', return_value=(store, 'test')) as storage:
            app._page_hash = calc_hash('documents')
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, 'Documents')
            self.assertIn('Extrait autorisé', [item.value for item in app.text])
            self.assertFalse(app.get('file_uploader'))
            for path in ('collections', 'test-docker', 'evaluation', 'configuration', 'gouvernance'):
                app._page_hash = calc_hash(path)
                app.run()
                self.assertEqual(app.title[0].value, 'Assistant documentaire')
            app._page_hash = calc_hash('test-mcp')
            app.run()
            self.assertEqual(app.title[0].value, 'Maintenance MCP')
            self.assertEqual(storage.call_count, 1)
        store.index.assert_not_called()
        store.delete.assert_not_called()

    def test_sidebar_restores_conversation_without_regeneration(self):
        app = self.app()
        self.login(app, 'tech-test')
        with patch('ui.agent_ui._progressive_run') as run:
            app.chat_input[0].set_value('Bonjour').run()
            next(button for button in app.button if button.label == 'Nouvelle conversation').click().run()
            app.chat_input[0].set_value('Merci').run()
            next(button for button in app.button if button.label == 'Bonjour').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('Bonjour. Je peux rechercher' in item.value for item in app.markdown))
        self.assertFalse(any('Avec plaisir' in item.value for item in app.markdown))
        run.assert_not_called()

    def test_wrong_credentials_and_rate_limit_across_tabs(self):
        for _ in range(auth.ACCOUNT_ATTEMPTS):
            app = self.app()
            self.login(app, 'tech-test', 'incorrect')
            self.assertEqual(app.error[0].value, 'Identifiants incorrects.')
            self.assertNotIn(SESSION_KEY, app.session_state)
        app = self.app()
        self.login(app, 'tech-test')
        self.assertIn('Trop de tentatives', app.error[0].value)

    def test_protected_routes_require_login(self):
        with (patch('ui.storage_management_ui.render_local_storage') as storage,
              patch('ui.agent_ui._catalog') as catalog):
            for path in ('', 'documents', 'collections', 'gouvernance', 'test-mcp', 'test-docker'):
                with self.subTest(path=path):
                    app = self.app(path)
                    self.assertFalse(app.exception)
                    self.assertEqual(app.title[0].value, 'MaintiDoc SAN')
            storage.assert_not_called()
            catalog.assert_not_called()

    def test_technician_cannot_call_index_entry_point(self):
        app = AppTest.from_string(
            "from app_storage import index_pdf\n"
            "index_pdf(None, b'', 'manual.pdf')"
        )
        app.session_state[SESSION_KEY] = auth.sign_in('tech-test', self.password)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.error[0].value, 'Accès refusé.')

    def test_expired_session_is_rejected_and_private_state_cleared(self):
        app = self.app()
        self.login(app, 'admin-test')
        app.session_state['agent_execution'] = {'test': 'contenu privé'}
        expiry = app.session_state[SESSION_KEY].expires_at
        with patch.object(auth, 'monotonic', return_value=expiry):
            app.run()
        self.assertFalse(app.exception)
        self.assertIn('session a expiré', app.info[0].value)
        self.assertNotIn(SESSION_KEY, app.session_state)
        self.assertNotIn('agent_execution', app.session_state)
