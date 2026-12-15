"""Régressions de la recherche hybride sans modèles à télécharger ni base active à modifier."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import pymupdf

from core.rag import fuse_rrf, keyword_search, retrieve, search_tables, select_evidence, validate_sources
from core.retrieval.search import best_passage, technical_codes
from vector_store import DocumentStore


class RetrievalTests(unittest.TestCase):
    def test_technical_codes_keep_identifier_and_separate_other_codes(self):
        for value in ('EV-11', 'EV11', 'EV -11', 'EV11 -'):
            with self.subTest(value=value):
                self.assertEqual(technical_codes(value), {'ev11'})
        self.assertEqual(technical_codes('DIAGFC02 - -'), {'diagfc02'})
        self.assertEqual(technical_codes('DIAG-FC-02'), {'diagfc02'})
        self.assertFalse(technical_codes('EV-11') & technical_codes('EV-12'))

    def test_real_alert_rows_rank_matching_code(self):
        table = dict(id='P04-TAB01', page=4, type='tableau', document_id='doc', text='',
                     rows=[['Code', 'Niveau', 'Observation', 'Actiondediagnostic'],
                           ['EV12 -', 'Orange', 'Capacité<15%', 'DIAGCAP02 - -'],
                           ['EV11 -', 'Orange', 'CheminFCdégradé', 'DIAGFC02 - -']])
        hit = search_tables('Que signifie EV-11 ?', [table], 1)[0]
        self.assertIn('EV11', hit['extrait'])
        self.assertIn('CheminFCdégradé', hit['extrait'])

    def test_count_question_prefers_equipment_count_over_model_identifier(self):
        table = dict(id='P01-TAB01', page=1, type='tableau', document_id='doc', text='',
                     rows=[['Élément', 'Valeurdedémonstration'],
                           ['Identifiantéquipement', 'SANFC3000 - -'],
                           ['Contrôleurs', 'Deuxcontrôleurs:AetB'],
                           ['Disques', '12disques:D01àD12']])
        for subject, value in (('disques', '12disques'), ('contrôleurs', 'Deuxcontrôleurs')):
            question = f'Combien de {subject} possède le SAN-FC 3000 ?'
            self.assertIn(value, best_passage(question, table))
            self.assertIn(value, search_tables(question, [table], 1)[0]['extrait'])
    def test_hybrid_queries_each_dense_channel_once_and_selects_evidence(self):
        doc = dict(document_id='doc', generation='gen', source_pdf='manual.pdf', sha256='sha')
        record = dict(id='text', document_id='doc', page=1, type='texte', text='Voyant orange')
        image = dict(id='image', document_id='doc', page=1, type='image', bytes=b'test')
        store = Mock()
        store.snapshot.return_value = nullcontext()
        store.documents.return_value = [doc]
        store.load.return_value = ([record], [], [image])
        store.search.side_effect = [
            [dict(id='text', page=1, type='texte', document_id='doc', rank=1, score=0.9)],
            [dict(id='image', page=1, type='image', document_id='doc', rank=1, score=0.8)],
        ]
        with (patch('core.retrieval.embeddings.encode_question', return_value=[1.0]),
              patch('core.retrieval.embeddings.encode_images_or_query', return_value=[[2.0]])):
            result = retrieve(store, 'doc', 'voyant orange', use_ocr=False, use_rerank=False)
        self.assertEqual(store.search.call_args_list, [
            call('text', [1.0], ['doc'], 16), call('images', [2.0], ['doc'], 16),
        ])
        self.assertEqual(result['ranked'][0]['id'], 'text')
        self.assertEqual(result['evidence'][0]['id'], 'text')
        self.assertEqual(result['errors'], {})

    def test_rrf_keeps_legacy_page_ranking_and_merges_distinct_elements(self):
        a, b = [dict(id=key, page=3, type='texte', document_id='doc', rank=rank)
                for rank, key in enumerate(('a', 'b'), 1)]
        self.assertEqual(fuse_rrf([a, b], []),
                         [dict(page=3, rrf=1 / 61, sources=['texte'], document_id='doc')])
        merged = fuse_rrf([a, a, b], [], k=20, keyword_hits=[dict(b, rank=1)], by_element=True)
        self.assertEqual([hit['id'] for hit in merged], ['b', 'a'])
        self.assertAlmostEqual(merged[1]['rrf'], 1 / 21)

    def test_keyword_matches_accents_and_retains_table_header(self):
        table = dict(id='a', page=1, type='tableau', document_id='doc', text='Température',
                     rows=[['Capteur', 'Valeur'], ['Température', '80 °C'], ['Tension', '12 V']])
        self.assertEqual(keyword_search('temperature', [table], 1)[0]['id'], 'a')
        self.assertEqual(search_tables('temperature', [table], 1)[0]['extrait'],
                         'Capteur: Température | Valeur: 80 °C')
        self.assertEqual(search_tables('pression', [table], 1), [])

    def test_evidence_filters_deduplicates_and_preserves_images(self):
        records = {key: dict(id=key, page=1, type='texte', text=text)
                   for key, text in [('a', 'Voyant orange'), ('b', 'Voyant orange'), ('c', 'Document annexe')]}
        records['d'] = dict(id='d', page=1, type='image', bytes=b'unit test image')
        hits = [dict(id=key, dense_score=score) for key, score in [('a', .8), ('b', .7), ('c', .1), ('d', .7)]]
        evidence, images = select_evidence('voyant orange', hits, records, max_chars=12, max_images=1)
        self.assertEqual([item['id'] for item in evidence], ['a', 'd'])
        self.assertEqual(sum(len(item['content']) for item in evidence if item['type'] != 'image'), 12)
        self.assertEqual([item['id'] for item in images], ['d'])

    def test_citations_check_document_page_and_excerpt(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DocumentStore(Path(directory))
            self.addCleanup(store.close)
            try:
                with pymupdf.open() as pdf:
                    pdf.new_page()
                    source = pdf.tobytes()

                def extract(_, __):
                    return ([dict(id='a', page=1, type='texte', text='Voyant orange fixe.')], [], [])

                doc, _ = store.index(source, 'témoin.pdf', extract,
                                     lambda texts: [[1., 0.] for _ in texts], lambda images: [])
                records, _, _ = store.load(doc['document_id'])
                record = dict(records[0], generation=doc['generation'],
                              source_pdf=doc['source_pdf'], source_sha256=doc['sha256'])
                evidence, _ = select_evidence('voyant', [dict(id='a')], {'a': record})
                response = {'citations': [dict(id='a', page=1), dict(id='a', page=2)]}
                result = validate_sources(store, doc, response, evidence)
                self.assertTrue(result['source_vérifiée'])
                self.assertEqual([entry['valide'] for entry in result['citations']], [True, False])
                self.assertTrue(result['preuves_insuffisantes'])
                evidence[0]['content'] = 'Contenu inventé'
                self.assertFalse(validate_sources(store, doc, response, evidence)['citations'][0]['valide'])
            finally:
                store.close()


if __name__ == '__main__':
    unittest.main()
