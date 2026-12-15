"""Régressions de la séparation des modes via Streamlit AppTest."""
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from tests.governance_fixture import governed_test_accounts
from tests.test_streamlit_security import as_admin


class SplitModeUITests(unittest.TestCase):
    def test_direct_works_without_catalog_or_graph(self):
        from ui import agent_ui, direct_ui
        self.enterContext(governed_test_accounts([]))
        with (patch.object(agent_ui, '_catalog', return_value=[]) as catalog,
              patch.object(agent_ui, '_progressive_run') as graph,
              patch.object(agent_ui, 'open_diagnostic_snapshot') as storage,
              patch.object(direct_ui, 'direct_answer', return_value={
                  'answer': 'Un réseau de stockage.', 'model': 'maintidoc-san:v1',
                  'backend': 'local', 'seconds': 0.2}) as direct):
            app = as_admin(AppTest.from_string('from ui.agent_ui import render_agent\nrender_agent()',
                                              default_timeout=30)).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, 'Assistant documentaire')
            next(item for item in app.radio if item.label == 'Mode de fonctionnement').set_value('direct').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, 'Assistant IA — sans RAG')
            catalog.reset_mock()
            app.chat_input[0].set_value('Que signifie SAN ?').run()
            self.assertFalse(app.exception)
            self.assertIn('Un réseau de stockage.', [item.value for item in app.markdown])
            self.assertFalse(any(item.label == 'Document' for item in app.selectbox))
            app.run()
            self.assertFalse(app.exception)
            direct.assert_called_once()
            catalog.assert_not_called()
            graph.assert_not_called()
            storage.assert_not_called()
