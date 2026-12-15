"""Node regressions with simulated model and source validator; no service calls."""
import unittest
from unittest.mock import patch
from core import agent
from core.agents.extractive import NOTE
from tests.test_final_repair import TEXT, ROW, MODEL


class FinalRepairNodeTests(unittest.TestCase):
    def proof(self, content, *, key='T', kind='texte', page=5):
        return agent.Proof(document_id='doc', generation_id='gen', generation='gen',
                           id=key, page=page, type=kind, content=content,
                           content_ref='test-ref', content_sha256='test-hash',
                           source_pdf='public.pdf', source_sha256='test-pdf-hash').model_dump(mode='json')

    def state(self, question, evidence):
        state = agent.initialize_state(question, 'doc', 'gen')
        state.update(intent='textual', evidence=evidence, iteration=1)
        return state

    def test_target_and_equipment_context(self):
        actual = self.proof(TEXT)
        row = self.proof(ROW, key='B', kind='tableau')
        distractor = self.proof('Jeu de questions pour le RAG multimodal\nQ05  Que signifie AX-17 ?', key='Q', page=7)
        state = self.state(f'Que signifie AX-17 dans le {MODEL} ?', [actual, row, distractor])
        update = agent.evaluate_node(state)
        self.assertTrue(update['evidence_sufficient'], update.get('evaluation'))
        self.assertEqual(update['evaluation']['relevant_ids'], ['T', 'B'])
        for question in ('Que signifie AX-99 ?', 'Que signifie AX-17 dans le BAIE-X 741 ?'):
            self.assertFalse(agent.evaluate_node(self.state(question, [actual, row, distractor]))['evidence_sufficient'])

    def test_fallback_is_validated_again_and_marked(self):
        state = self.state(f'Que signifie AX-17 dans le {MODEL} ?', [self.proof(TEXT)])
        state.update(evidence_sufficient=True, context=state['evidence'], response={
            'status': 'insufficient_evidence', 'answer': '', 'citations': [], 'uncertainties': []})
        reports = []
        def validate(registry, name, params, schema):
            self.assertEqual(name, 'validate_answer')
            reports.append(params.response)
            return agent.ValidationResult(document_id='doc', generation_id='gen',
                source_vérifiée=True, pages_pdf=5, erreur_source=None,
                citations=[agent.CitationCheck(citation=c, valide=True) for c in params.response.citations],
                affirmations=[agent.ClaimCheck(affirmation=params.response.answer, passage_retrouvé=True)] if params.response.answer else [],
                preuves_insuffisantes=not bool(params.response.answer))
        with patch.object(agent, '_tool_result', side_effect=validate):
            update = agent.validate_node(state, registry={})
        self.assertEqual(len(reports), 2)
        self.assertEqual(update['validation_status'], 'valid')
        self.assertEqual(update['trace'][-1]['answer_origin'], 'literal_definition')
        final = agent.finalize_node(state | update)['final_result']
        self.assertEqual(final['status'], 'answered')
        self.assertIn(NOTE, final['uncertainties'])

    def test_fallback_never_publishes_when_source_or_second_validation_fails(self):
        state = self.state('Que signifie AX-17 ?', [self.proof(TEXT)])
        state.update(evidence_sufficient=True, context=state['evidence'], response={
            'status': 'insufficient_evidence', 'answer': '', 'citations': [], 'uncertainties': []})
        def result(source_ok):
            return agent.ValidationResult(document_id='doc', generation_id='gen', source_vérifiée=source_ok,
                pages_pdf=5, erreur_source=None if source_ok else 'source error', citations=[],
                affirmations=[], preuves_insuffisantes=True)
        with patch.object(agent, '_tool_result', return_value=result(False)) as tool:
            update = agent.validate_node(state, registry={})
            self.assertEqual(tool.call_count, 1)
        self.assertIsNone(update['answer'])
        with patch.object(agent, '_tool_result', side_effect=[result(True), result(False)]) as tool:
            update = agent.validate_node(state, registry={})
            self.assertEqual(tool.call_count, 2)
        self.assertIsNone(update['answer'])
        self.assertEqual(update['validation_status'], 'invalid')

    def test_single_heading_is_not_procedure(self):
        self.assertFalse(agent._has_procedure_steps('4. Voyants et événements'))
        self.assertTrue(agent._has_procedure_steps('1. Lire le journal. 2. Noter les résultats.'))
