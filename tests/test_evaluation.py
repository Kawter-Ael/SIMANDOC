import json
import unittest
from pathlib import Path
from core.evaluation import agent_case, paired_report, ranking_metrics, read_jsonl, score_prediction, token_f1

ROOT = Path(__file__).resolve().parents[1]

class EvaluationTests(unittest.TestCase):
    def test_rank_duplicates_and_cutoff(self):
        result = ranking_metrics(['A','B'], ['A','A','X','B'])
        self.assertEqual(result['Recall@5'], 1)
        self.assertLess(result['nDCG@5'], 1)
        self.assertEqual(result['MRR@10'], 1)
        self.assertEqual(ranking_metrics(['A'], ['X']*10+['A'])['MRR@10'], 0)
        self.assertEqual(ranking_metrics(['A','B'], ['A','X','X','X','X','B'])['Recall@5'], .5)
    def test_perfect_and_empty_rank(self):
        self.assertEqual(ranking_metrics(['A','B'], ['B','A']), {'Recall@5':1,'nDCG@5':1,'MRR@10':1})
        self.assertEqual(ranking_metrics(['A'], []), {'Recall@5':0,'nDCG@5':0,'MRR@10':0})
        with self.assertRaises(ValueError): ranking_metrics([], [])
    def test_reserved_dataset_and_pairing(self):
        ref = read_jsonl((ROOT/'artifacts/agent/evaluation/san_sft_test_reference.jsonl').read_bytes())
        self.assertEqual(len(ref),44)
        self.assertEqual(len({x['document'] for x in ref}), 2)
        good = [dict(x, prediction=json.dumps(x['expected'])) for x in ref]
        bad = [dict(x, prediction='not json') for x in ref]
        report=paired_report(ref,bad,list(reversed(good)))
        self.assertEqual(report['n'],44)
        self.assertTrue(all(x['avant']==0 and x['apres']==1 for x in report['summary']))
        for rows in [good[:-1],good+[good[0]], [dict(good[0],expected={})]+good[1:]]:
            with self.assertRaises(ValueError): paired_report(ref, rows, good)
    def test_invalid_citation(self):
        ref={'expected':{'status':'answered','answer':'two paths','citations':[{'evidence_id':'P1','page':1,'excerpt':'two paths'}]},'evidence':[{'id':'P1','page':1,'text':'There are two paths.'}]}
        answer=dict(ref['expected'], uncertainties=[])
        self.assertEqual(score_prediction(json.dumps(answer),ref)['citations_valid'],1)
        answer['citations']=[{'evidence_id':'P1','page':1,'excerpt':'fabricated'}]
        self.assertEqual(score_prediction(json.dumps(answer),ref)['citations_valid'],0)
        self.assertEqual(score_prediction('{}',ref)['json_valid'],0)
        self.assertEqual(token_f1('a b','a c'),.5)
    def test_agent_abstention_and_error_distinct(self):
        item={'id':'X','behavior':'abstain','intent':'technical_value','evidence':[]}
        self.assertEqual(agent_case(item,{'status':'technical_error'},1)['Statut correct'],0)
        self.assertEqual(agent_case(item,{'status':'insufficient_evidence'},1)['Statut correct'],1)
    def test_agent_citation_and_anchor(self):
        item={'id':'T','behavior':'answer','intent':'textual','evidence':['P1'],'anchors':['deux']}
        r=agent_case(item,{'status':'answered','answer':'Deux chemins','citations':[{'id':'P1','page':1}]},.2)
        self.assertEqual(r['Citations'],'P1')
        self.assertEqual(r['Ancres retrouvées'],1)
        self.assertIsNone(r['Exactitude humaine (0/1)'])
