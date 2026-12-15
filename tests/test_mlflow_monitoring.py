import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from core.monitoring import audit_summary
from scripts.log_mlflow import ApiError, log_report, project_report, SFT


def rag():
    return {'n': 14, 'ocr': False, 'rerank': True, 'cases_with_errors': 2,
            'metrics': {'Recall@5': .8, 'nDCG@5': .7, 'MRR@10': .9},
            'rows': [{'question': 'PRIVATE_TEST_QUESTION'}], 'document_sha256': 'PRIVATE_HASH'}


class MonitoringTests(unittest.TestCase):
    def test_audit_redaction(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / 'audit.jsonl'
            p.write_text('\n'.join([json.dumps({'event': 'rag_query', 'status': 'success', 'user_id': 'PRIVATE'}),
                                    'bad json', json.dumps({'event': 'mcp_call', 'status': 'denied'}),
                                    json.dumps({'event': 'PRIVATE', 'status': 'success'}),
                                    json.dumps({'event': [], 'status': 'error'})]), encoding='utf-8')
            result = audit_summary(p)
            self.assertEqual(result['n'], 2)
            self.assertEqual(result['statuses']['denied'], 1)
            self.assertNotIn('PRIVATE', json.dumps(result))

    def test_tail_boundary(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / 'audit.jsonl'
            line = json.dumps({'event': 'rag_query', 'status': 'error'}).encode() + b'\n'
            p.write_bytes(line * 3)
            self.assertEqual(audit_summary(p, max_bytes=len(line))['n'], 1)
            self.assertEqual(audit_summary(p, max_bytes=len(line)+3)['n'], 1)

    def test_rag_projection(self):
        params, metrics = project_report('rag', rag())
        self.assertEqual(params['n'], '14')
        self.assertEqual(metrics['recall_at_5'], .8)
        self.assertNotIn('PRIVATE', json.dumps([params, metrics]))

    def test_bad_metrics(self):
        for value in (float('nan'), float('inf'), True, 1.1, -1, '0.9'):
            data = rag(); data['metrics']['Recall@5'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                project_report('rag', data)

    def test_sft_comparison(self):
        data = {'n': 44, 'summary': [{'groupe': 'ensemble', 'n': 44, 'metrique': m, 'avant': .25, 'apres': .75, 'delta': .5} for m in SFT]}
        params, metrics = project_report('sft', data)
        self.assertEqual(len(metrics), 18)
        self.assertEqual(metrics['answer_f1_delta'], .5)
        data['summary'][0]['delta'] = .6
        with self.assertRaises(ValueError):
            project_report('sft', data)

    def test_agent(self):
        data = {'n': 2, 'status_accuracy': .5, 'rows': [{'Statut correct': 0, 'Durée (s)': 1, 'Réponse obtenue': 'PRIVATE'}, {'Statut correct': 1, 'Durée (s)': 3}]}
        _, metrics = project_report('agent', data)
        self.assertEqual(metrics, {'status_accuracy': .5, 'mean_latency_seconds': 2.0})
        data['status_accuracy'] = 1
        with self.assertRaises(ValueError):
            project_report('agent', data)

    def test_monitoring_projection(self):
        data = {'scope': 'current_audit_tail', 'n': 3, 'statuses': {'success': 1, 'denied': 1, 'error': 1}}
        self.assertEqual(project_report('monitoring', data)[1]['event_count'], 3)
        data['n'] = 4
        with self.assertRaises(ValueError):
            project_report('monitoring', data)

    def test_api_new_run(self):
        api = Mock(side_effect=[ApiError(404, 'RESOURCE_DOES_NOT_EXIST'), {'experiment_id': '1'}, {'run': {'info': {'run_id': 'r'}}}, {}, {}])
        self.assertEqual(log_report('rag', rag(), api), 'r')
        self.assertEqual(api.call_args_list[-1].args[2]['status'], 'FINISHED')
        self.assertNotIn('PRIVATE', str(api.call_args_list))

    def test_api_failed_run(self):
        api = Mock(side_effect=[{'experiment': {'experiment_id': '1'}}, {'run': {'info': {'run_id': 'r'}}}, ApiError(500, 'INTERNAL_ERROR'), {}])
        with self.assertRaises(ApiError):
            log_report('rag', rag(), api)
        self.assertEqual(api.call_args_list[-1].args[2]['status'], 'FAILED')
