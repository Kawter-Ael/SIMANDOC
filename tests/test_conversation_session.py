"""Isolation et restauration des conversations de la session Streamlit."""
import unittest
from unittest.mock import patch

from ui import agent_ui as ui


class ConversationSessionTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.patcher = patch.object(ui.st, 'session_state', self.state)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_switch_restores_history_without_running_graph(self):
        data = ui._conversation_store('alice')
        first = data['active']
        data['items'][first]['title'] = 'Question A'
        self.state['agent_chat_history'] = [{'question': 'A', 'answer': 'Réponse A', 'seconds': 1.2}]
        self.state['agent_chat_scope'] = ('doc', 'g1', {'classification': 'internal'}, 'alice')
        ui._switch_conversation(data)
        self.assertNotIn('agent_chat_history', self.state)
        self.state['agent_chat_history'] = [{'question': 'B', 'answer': 'Réponse B'}]
        with patch.object(ui, '_progressive_run') as run:
            ui._switch_conversation(data, first)
        run.assert_not_called()
        self.assertEqual(self.state['agent_chat_history'][0]['answer'], 'Réponse A')
        self.assertEqual(self.state['agent_chat_history'][0]['seconds'], 1.2)

    def test_different_user_cannot_restore_other_users_state(self):
        data = ui._conversation_store('alice')
        self.state['agent_chat_history'] = [{'answer': 'privé'}]
        ui._switch_conversation(data)
        other = ui._conversation_store('bob')
        self.assertEqual(other['owner'], 'bob')
        self.assertEqual(len(other['items']), 1)
        self.assertNotIn('agent_chat_history', self.state)

    def test_revoked_generation_discards_history_and_title(self):
        data = ui._conversation_store('alice')
        data['items'][data['active']]['title'] = 'Question sensible'
        self.state['agent_chat_scope'] = ('doc', 'old', {'classification': 'internal'}, 'alice')
        self.state['agent_chat_history'] = [{'answer': 'privé'}]
        with (patch.object(ui, 'require_permission'), patch.object(ui, 'current_user', return_value={'username': 'alice'}),
              patch.object(ui, '_catalog', return_value=[]), patch.object(ui, 'get_authorized_documents', return_value=[]),
              patch.object(ui.st, 'button', return_value=False), patch.object(ui.st, 'caption')):
            ui.render_conversation_sidebar(part='history')
        self.assertNotIn('agent_chat_history', self.state)
        self.assertEqual(data['items'][data['active']]['title'], 'Nouvelle conversation')


if __name__ == '__main__':
    unittest.main()
