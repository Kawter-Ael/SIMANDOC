import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from core.qdrant_storage import EncodedBatch, EncoderProfile, UNKNOWN, digest, entry_digest, read_vector, vector_path
from rag_core import build_context, fuse_rrf, validate_citations
from vector_store import DocumentStore, StorageError, atomic_json


class StoredEmbeddingsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = DocumentStore(root=temp.name, vector_path=Path(temp.name) / 'qdrant')
        self.addCleanup(self.store.close)
        self.pdf = b'%PDF phase 3B'
        self.texts = [
            {'id': 'P02-TEXT', 'page': 2, 'type': 'texte', 'text': 'Voyant orange'},
            {'id': 'P03-TEXT', 'page': 3, 'type': 'texte', 'text': 'Vérifier le port'},
        ]
        output = io.BytesIO()
        Image.new('RGB', (2, 1), 'blue').save(output, format='PNG')
        self.images = [{'id': 'P02-IMG01', 'page': 2, 'type': 'image', 'width': 2,
                        'height': 1, 'bytes': output.getvalue()}]
        self.extract = Mock(side_effect=lambda *_: (self.texts, [], self.images))
        self.text_settings = EncoderProfile('a' * 40, {'prompt': '', 'max_length': 512}, True, 2)
        self.image_settings = EncoderProfile('b' * 40, {'size': 224}, True, 2)
        self.text_profile = Mock(side_effect=lambda: self.text_settings)
        self.image_profile = Mock(side_effect=lambda: self.image_settings)
        self.text_encoder = Mock(side_effect=lambda values: self.encoded(
            [[1, 0] if text == 'Voyant orange' else [0, 1] for text in values], self.text_settings))
        self.image_encoder = Mock(side_effect=lambda values: self.encoded(
            [[1, 0]] * len(values), self.image_settings))

    @staticmethod
    def encoded(values, profile):
        return EncodedBatch(values, profile.revision, profile.preprocessing, profile.normalize)

    def index(self, **kwargs):
        return self.store.index(self.pdf, 'test.pdf', self.extract, self.text_encoder, self.image_encoder,
                                text_profile=self.text_profile, image_profile=self.image_profile, **kwargs)

    def first_index(self):
        doc, _ = self.index()
        for mock in (self.extract, self.text_encoder, self.image_encoder, self.text_profile, self.image_profile):
            mock.reset_mock()
        return doc

    def provenance(self, doc):
        path = self.store.resolve(doc['provenance_ref'])
        return path, json.loads(path.read_bytes())

    def test_all_compatible_even_when_proofs_are_reordered(self):
        first = self.first_index()
        self.texts.reverse()
        second, _ = self.index(force=True)
        self.text_encoder.assert_not_called()
        self.image_encoder.assert_not_called()
        self.assertNotEqual(first['generation'], second['generation'])
        path, provenance = self.provenance(second)
        self.assertEqual(provenance['schema_version'], 2)
        for proof, vector in [('P02-TEXT', [1, 0]), ('P03-TEXT', [0, 1])]:
            self.assertEqual(read_vector(path.parent, provenance['embeddings'][proof]).tolist(), vector)
        self.assertTrue(self.provenance(first)[0].exists())
        self.assertTrue(self.store._points('maintidoc_text', first['generation']))

    def test_first_import_publishes_multiple_batches_in_a_new_collection(self):
        doc, reused = self.index(batch_size=1)
        self.assertFalse(reused)
        self.assertEqual(doc['counts'], {'text': 2, 'images': 1})
        self.assertEqual(self.text_encoder.call_count, 2)
        self.assertEqual(self.store.verify(doc['document_id']), [])
        self.assertEqual({point.payload['element_id']
                          for point in self.store._points('maintidoc_text', doc['generation'])},
                         {'P02-TEXT', 'P03-TEXT'})
        self.assertEqual(len(self.provenance(doc)[1]['embeddings']), 3)

    def test_missing_vector_only_encodes_its_proof(self):
        first = self.first_index()
        path, provenance = self.provenance(first)
        vector_path(path.parent, provenance['embeddings']['P03-TEXT']['point_id']).unlink()
        self.index(force=True)
        self.text_encoder.assert_called_once_with(['Vérifier le port'])
        self.image_encoder.assert_not_called()

    def test_unknown_revision_and_different_preprocessing(self):
        self.first_index()
        self.text_settings = EncoderProfile(UNKNOWN, self.text_settings.preprocessing, True, 2)
        self.image_settings = EncoderProfile('b' * 40, {'size': 256}, True, 2)
        self.index(force=True)
        self.text_encoder.assert_called_once_with(['Voyant orange', 'Vérifier le port'])
        self.image_encoder.assert_called_once()

    def test_changed_content_only_encodes_changed_proof(self):
        self.first_index()
        self.texts[0]['text'] = 'Voyant rouge'
        self.index(force=True)
        self.text_encoder.assert_called_once_with(['Voyant rouge'])
        self.image_encoder.assert_not_called()

    def test_matching_proof_can_come_from_an_archived_committed_generation(self):
        first = self.first_index()
        self.texts[0]['text'] = 'Voyant rouge'
        self.index(force=True)
        self.text_encoder.reset_mock()
        self.texts[0]['text'] = 'Voyant orange'
        latest, _ = self.index(force=True)
        self.text_encoder.assert_not_called()
        self.assertNotEqual(first['generation'], latest['generation'])

    def test_corrupt_or_swapped_vector_is_rejected(self):
        first = self.first_index()
        path, manifest = self.provenance(first)
        a, b = (vector_path(path.parent, manifest['embeddings'][proof]['point_id'])
                for proof in ('P02-TEXT', 'P03-TEXT'))
        a.write_bytes(b.read_bytes())
        b.write_bytes(b'corrompu')
        self.index(force=True)
        self.text_encoder.assert_called_once_with(['Voyant orange', 'Vérifier le port'])
        self.image_encoder.assert_not_called()

    def test_second_import_returns_before_candidate_lookup_or_encoding(self):
        first = self.first_index()
        with patch('vector_store.candidate_entries', side_effect=AssertionError('candidate lookup')):
            self.assertEqual(self.index(), (first, True))
        for mock in (self.extract, self.text_profile, self.image_profile, self.text_encoder, self.image_encoder):
            mock.assert_not_called()

    def test_failure_keeps_active_and_does_not_reuse_staged_generation(self):
        first = self.first_index()
        self.texts[0]['text'] = 'Voyant rouge'
        with patch.object(self.store, '_commit', side_effect=OSError('publication interrompue')):
            with self.assertRaisesRegex(OSError, 'publication interrompue'):
                self.index(force=True)
        self.assertEqual(self.store.documents(), [first])
        self.assertEqual(self.store.verify(first['document_id']), [])
        self.text_encoder.reset_mock()
        retried, _ = self.index(force=True)
        self.text_encoder.assert_called_once_with(['Voyant rouge'])
        self.assertEqual(retried['revision'], first['revision'] + 2)

    def test_phase_3a_manifest_readable_and_not_reused_for_rebuild(self):
        first = self.first_index()
        path, manifest = self.provenance(first)
        manifest['schema_version'] = 1
        for proof, entry in manifest['embeddings'].items():
            vector_path(path.parent, entry['point_id']).unlink()
            del entry['vector']['file_sha256']
            name = 'maintidoc_images' if 'IMG' in proof else 'maintidoc_text'
            self.store.client.set_payload(name, {'provenance_entry_sha256': entry_digest(entry)},
                                          points=[entry['point_id']], wait=True)
        atomic_json(path, manifest)
        legacy = json.loads(self.store.manifest_path.read_bytes())
        doc = legacy['documents'][first['document_id']]
        doc['provenance_sha256'] = digest(path.read_bytes())
        atomic_json(self.store.manifest_path, legacy)
        self.store.manifest = legacy
        self.assertEqual(self.index(), (doc, True))
        self.index(force=True)
        self.text_encoder.assert_called_once()
        self.image_encoder.assert_called_once()

    def test_multimodal_results_keep_citations_after_reuse(self):
        first = self.first_index()
        self.index(force=True)
        document_id = first['document_id']
        text_hits = self.store.search('text', [1, 0], [document_id], 1)
        image_hits = self.store.search('images', [1, 0], [document_id], 1)
        evidence, _ = build_context(fuse_rrf(text_hits, image_hits), *self.store.load(document_id))
        citations = [{'id': 'P02-TEXT', 'page': 2}, {'id': 'P02-IMG01', 'page': 2}]
        self.assertEqual(validate_citations({'citations': citations}, evidence),
                         [(citation, True) for citation in citations])

    def test_staged_point_with_wrong_values_cannot_activate(self):
        first = self.first_index()
        original = self.store.client.upsert

        def wrong_vector(name, *, points, wait):
            points[0].vector = [-1, 0]
            return original(name, points=points, wait=wait)

        with patch.object(self.store.client, 'upsert', side_effect=wrong_vector):
            with self.assertRaisesRegex(StorageError, 'Valeurs du point incohérentes'):
                self.index(force=True)
        self.assertEqual(self.store.documents(), [first])
