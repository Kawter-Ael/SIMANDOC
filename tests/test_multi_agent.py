"""Tests de dispatch, d'orchestration et de confidentialite de la phase 6."""

import json
from contextlib import contextmanager
from threading import RLock
import unittest
from unittest.mock import Mock, patch

from langchain_core.tools import StructuredTool

from core import agent
from core.agents import models, tracing
from core.agents.orchestrator import build_multi_agent_graph
from core.agents.tools import retrieval_tools
from tests import test_agent


class MultiAgentTests(unittest.TestCase):
    def test_structured_tool_executes_through_tool_node(self):
        def search(query: str) -> dict:
            return {"value": query}

        tool = StructuredTool.from_function(search, name="search_text", description="Recherche synthetique")
        lookup = retrieval_tools({tool.name: tool})
        self.assertEqual(lookup["search_text"].invoke({"query": "table"}), {"value": "table"})

    @staticmethod
    def install_bounded_snapshot(store):
        """Use a real thread-owned lock; a regression fails rather than hangs."""
        lock = RLock()

        @contextmanager
        def snapshot():
            if not lock.acquire(timeout=2):
                raise TimeoutError("Cross-thread document lock blocked retrieval")
            try:
                yield store
            finally:
                lock.release()

        store.snapshot.side_effect = snapshot
        return lock

    def test_generation_change_between_tool_calls_discards_all_evidence(self):
        fixture = test_agent.WorkflowNodeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        lock = self.install_bounded_snapshot(fixture.store)
        fixture.plan()
        fixture.store.search.return_value = [{'id': 'T', 'rank': 1, 'score': 0.7}]
        tools = retrieval_tools(fixture.tools)
        original = tools['search_text'].func

        def change_generation(**params):
            result = original(**params)
            with lock:
                fixture.document['generation'] = 'next-gen'
            return result

        tools['search_text'] = tools['search_text'].model_copy(update={'func': change_generation})
        with patch.object(agent.embedding_models, 'encode_question', return_value=[1]):
            result = agent.retrieve_node(fixture.state, registry=tools, store=fixture.store)
        self.assertEqual(result['status'], 'generation_changed')
        self.assertEqual(result['hits'], [])
        self.assertEqual(result['evidence'], [])
        self.assertEqual(result['citations'], [])

    def test_specialists_publish_only_validated_answer(self):
        fixture = test_agent.CompiledAgentGraphTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.install_bounded_snapshot(fixture.store)
        graph = build_multi_agent_graph(fixture.store, generate=fixture.generate, verify=Mock())
        state = agent.initialize_state("Quel est le couple de serrage ?", "doc", "gen")
        with patch.object(agent.rag, "validate_sources", return_value={
            "source_vérifiée": True, "pages_pdf": 2, "erreur_source": None,
            "citations": [{"citation": {"id": "T", "page": 2}, "valide": True}],
            "affirmations": [{"affirmation": "Une affirmation vérifiée.", "passage_retrouvé": True}],
            "preuves_insuffisantes": False,
        }):
            result = agent.invoke_agent(graph, state)
        owners = {row.get("agent") for row in result["trace"]}
        self.assertTrue({"retrieval_agent", "reasoning_agent", "validation_agent"} <= owners)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["validation_status"], "valid")
        self.assertIn("retrieval_agent", agent.agent_graph_mermaid(graph))

    def test_unsupported_claims_retry_without_retrieval(self):
        state = agent.initialize_state('Quel état ?', 'doc', 'gen')
        state.update(evidence_sufficient=True, context=[{'id': 'proof'}], validation_status='invalid',
                     response={'status': 'answered', 'answer': 'Une affirmation', 'citations': []},
                     validation={'source_vérifiée': True, 'erreur_source': None,
                                 'citations': [{'valide': True}],
                                 'affirmations': [{'passage_retrouvé': False}]})
        self.assertEqual(agent._correction_feedback(state), ['unsupported_claims'])
        self.assertEqual(agent.route_after_validate(state), 'generate')
        state['correction_count'] = state['max_corrections']
        self.assertEqual(agent.route_after_validate(state), 'finalize')
        state['correction_count'] = 0
        state['validation']['citations'][0]['valide'] = False
        self.assertEqual(agent._correction_feedback(state), [])

    def test_exhausted_formulation_correction_does_not_repeat_retrieval(self):
        from time import monotonic
        from core.agents.orchestrator import _step
        report = {'source_vérifiée': True, 'erreur_source': None, 'preuves_insuffisantes': True,
                  'citations': [{'valide': True}], 'affirmations': [{'passage_retrouvé': False}]}
        state = agent.initialize_state('Quel état ?', 'doc', 'gen')
        state.update(deadline=monotonic() + 10, iteration=1, correction_count=1,
                     evidence_sufficient=True, context=[{'id': 'proof'}],
                     response={'status': 'answered', 'answer': 'Texte', 'citations': []},
                     validation_status='invalid', validation=report)
        update = {'trace': [{'event': 'validate', 'outcome': 'invalid'}]}
        with patch.object(agent, '_with_graph_trace', return_value=lambda _: update):
            result = _step('validate', Mock(), None)(state)
        self.assertEqual(result['next_step'], 'finalize')

    def test_denial_precedes_document_operations(self):
        store = Mock()
        graph = build_multi_agent_graph(store, verify=Mock(side_effect=PermissionError))
        with self.assertRaises(PermissionError):
            agent.invoke_agent(graph, agent.initialize_state("Quel couple ?", "doc", "gen"))
        self.assertEqual(store.mock_calls, [])

    def test_groq_refuses_confidential_scope_even_if_enabled(self):
        with patch.dict("os.environ", MAINTIDOC_MODEL_BACKEND="groq", MAINTIDOC_GROQ_ALLOW_PUBLIC="true"):
            for classification in ("confidential", "internal", None):
                self.assertIsNone(models.generation_backend(
                    {"governance": {"classification": classification}}, Mock()))


class LangSmithTests(unittest.TestCase):
    TRACE = [{"event": "generate", "agent": "reasoning_agent", "duration_ms": 12,
              "decision": "ANSWER_READY", "tools": ["generate_answer", "secret-mcp"],
              "question": "confidential-question", "content": "confidential-proof",
              "tokens": {"input_tokens": 12, "output_tokens": 7, "private": "secret-mcp"}}]

    def test_disabled_never_creates_client(self):
        with patch.dict("os.environ", LANGSMITH_TRACING="false"), patch.object(tracing, "_client") as client:
            tracing.publish(self.TRACE, "answered")
        client.assert_not_called()

    def test_trace_payload_supervises_generation_without_content(self):
        captured = []

        def capture(span):
            captured.append({"name": span.name, "metadata": span.extra,
                             "inputs": span.inputs, "outputs": span.outputs})

        from langsmith import Client
        client = Client(api_key="test-only", api_url="http://localhost:9", auto_batch_tracing=False)
        with (patch.dict("os.environ", LANGSMITH_TRACING="true", LANGSMITH_API_KEY="test-only"),
              patch.object(tracing, "_client", return_value=client),
              patch.object(tracing.RunTree, "post", capture)):
            tracing.publish(self.TRACE, "answered")
        self.assertEqual([record["name"] for record in captured],
                         ["MaintiDoc Multi-Agent", "Reasoning Agent", "LLM Generation"])
        encoded = json.dumps(captured)
        for private in ("confidential-question", "confidential-proof", "secret-mcp", "test-only"):
            self.assertNotIn(private, encoded)
        self.assertIn("generate_answer", encoded)
        self.assertEqual(captured[-1]["metadata"]["metadata"]["tokens"],
                         {"input_tokens": 12, "output_tokens": 7})

    def test_trace_failure_is_non_blocking(self):
        with (patch.dict("os.environ", LANGSMITH_TRACING="true", LANGSMITH_API_KEY="test-only"),
              patch.object(tracing, "_client", side_effect=OSError("secret-api-error"))):
            self.assertIsNone(tracing.publish(self.TRACE, "answered"))
