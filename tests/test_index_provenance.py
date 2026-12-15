from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from PIL import Image

from embedding_models import encode_images_with_provenance, encode_text_with_provenance
from core.qdrant_storage import EncodedBatch, UNKNOWN, digest
from vector_store import DocumentStore, StorageError, atomic_json


class IndexProvenanceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = DocumentStore(root=self.root, vector_path=self.root / 'qdrant')
        self.addCleanup(self.store.close)
        self.pdf = b'%PDF-fixture'
        self.text = ' Preuve SAN.\n'
        self.image = Image.new('RGB', (2, 1), (1, 2, 3))
        output = io.BytesIO()
        self.image.save(output, format='PNG')
        self.extract = Mock(return_value=(
            [{'id': 'P02-TEXT', 'page': 2, 'type': 'texte', 'text': self.text,
              'extraction_origin': 'pymupdf'}],
            [],
            [{'id': 'P02-IMG01', 'page': 2, 'type': 'image', 'bytes': output.getvalue(),
              'extraction_origin': 'notebook', 'notebook_element_id': 'p02_image_01'}],
        ))
        self.text_encoder = Mock(return_value=EncodedBatch(
            [[1, 0]], UNKNOWN, {'prompt': '', 'max_seq_length': 512}, True))
        self.image_encoder = Mock(return_value=EncodedBatch(
            [[0, 1]], 'a' * 40, {'image_processor': {'do_resize': True}}, True))

    def index(self, **kwargs):
        return self.store.index(self.pdf, 'test.pdf', self.extract,
                                self.text_encoder, self.image_encoder, **kwargs)

    def test_manifest_matches_extraction_inputs_and_points(self):
        doc, reused = self.index()
        self.assertFalse(reused)
        path = self.store.resolve(doc['provenance_ref'])
        manifest = json.loads(path.read_bytes())
        self.assertEqual(path.parent, self.store.resolve(doc['content_ref']).parent)
        self.assertEqual(digest(path.read_bytes()), doc['provenance_sha256'])
        self.assertEqual(manifest['extraction']['pdf_sha256'], digest(self.pdf))
        proof = manifest['extraction']['proofs']['P02-IMG01']
        self.assertEqual(proof['origin'], 'notebook')
        self.assertEqual(proof['notebook_element_id'], 'p02_image_01')
        self.assertEqual(proof['content_sha256'], digest(self.store.resolve(proof['content_ref']).read_bytes()))
        embeddings = manifest['embeddings']
        self.assertEqual(embeddings['P02-TEXT']['input']['sha256'], digest(self.text.encode('utf-8')))
        self.assertEqual(embeddings['P02-TEXT']['revision'], UNKNOWN)
        self.assertEqual(embeddings['P02-IMG01']['input'],
                         {'format': 'RGB', 'size': [2, 1], 'sha256': digest(self.image.tobytes())})
        self.assertEqual(embeddings['P02-IMG01']['revision'], 'a' * 40)
        self.assertEqual(embeddings['P02-IMG01']['vector']['dimension'], 2)
        hits = self.store.search('images', [0, 1], [doc['document_id']], 1)
        self.assertEqual(hits[0]['id'], 'P02-IMG01')
        self.assertEqual(hits[0]['page'], 2)
        self.assertEqual(self.store.verify(doc['document_id']), [])

    def test_altered_manifest_is_rejected_even_with_updated_file_hash(self):
        doc, _ = self.index()
        path = self.store.resolve(doc['provenance_ref'])
        original = json.loads(path.read_bytes())
        for change, message in (
            (lambda m: m['embeddings'].pop('P02-TEXT'), 'incomplet'),
            (lambda m: m['embeddings']['P02-TEXT']['input'].update(sha256='0' * 64), 'incohérente'),
            (lambda m: m['embeddings']['P02-TEXT'].update(revision='b' * 40), 'du point'),
        ):
            with self.subTest(message=message):
                altered = deepcopy(original)
                change(altered)
                atomic_json(path, altered)
                doc['provenance_sha256'] = digest(path.read_bytes())
                self.assertTrue(any(message in error for error in self.store._verify(doc)))

    def test_valid_and_legacy_generations_are_reused(self):
        doc, _ = self.index()
        self.extract.reset_mock()
        self.text_encoder.reset_mock()
        self.image_encoder.reset_mock()
        self.assertEqual(self.index(), (doc, True))
        legacy = json.loads((self.root / 'documents.json').read_bytes())
        old_doc = legacy['documents'][doc['document_id']]
        old_doc.pop('provenance_ref')
        old_doc.pop('provenance_sha256')
        self.store._commit(legacy)
        self.assertEqual(self.index(), (old_doc, True))
        self.extract.assert_not_called()
        self.text_encoder.assert_not_called()
        self.image_encoder.assert_not_called()

    def test_interruption_retains_extraction_and_active_generation(self):
        active, _ = self.index()
        active_catalog = (self.root / 'documents.json').read_bytes()
        self.image_encoder.side_effect = RuntimeError('interruption simulée')
        with self.assertRaisesRegex(RuntimeError, 'interruption simulée'):
            self.index(force=True)
        active_folder = self.store.resolve(active['content_ref']).parent
        interrupted, = [p for p in active_folder.parent.iterdir() if p != active_folder]
        extraction = json.loads((interrupted / 'extraction.json').read_bytes())
        self.assertEqual(extraction['records_sha256'], digest((interrupted / 'records.json').read_bytes()))
        self.assertEqual(set(extraction['proofs']), {'P02-TEXT', 'P02-IMG01'})
        self.assertEqual((self.root / 'documents.json').read_bytes(), active_catalog)
        self.assertEqual(self.store.verify(active['document_id']), [])

    def test_invalid_staged_provenance_cannot_activate(self):
        active, _ = self.index()
        self.text_encoder.return_value = EncodedBatch([[1, 0]], '', {'prompt': ''}, True)
        with self.assertRaisesRegex(StorageError, 'Provenance incohérente'):
            self.index(force=True)
        self.assertEqual(self.store.documents(), [active])


class EncoderProvenanceTests(unittest.TestCase):
    def test_wrappers_capture_loaded_settings_without_changing_inputs(self):
        revision = 'b' * 40
        module = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(_commit_hash=revision)),
            tokenizer=SimpleNamespace(truncation_side='right', padding_side='left'),
            processor=SimpleNamespace(image_processor=SimpleNamespace(
                to_json_string=lambda: '{"do_resize": true, "size": {"height": 224}}')),
        )
        backend = MagicMock()
        backend.__getitem__.return_value = module
        backend.prompts = {'text': 'passage: '}
        backend.max_seq_length = 256
        with patch('embedding_models.text_model') as model_factory:
            model = model_factory.return_value
            model._model = backend
            model.normalize = True
            values = [' SAN ']
            batch = encode_text_with_provenance(values)
            model.get_text_embedding_batch.assert_called_once_with(values, show_progress=False)
        self.assertEqual(batch.revision, revision)
        self.assertEqual(batch.preprocessing['prompt'], 'passage: ')
        self.assertEqual(batch.preprocessing['max_seq_length'], 256)
        with patch('embedding_models.image_model') as model_factory:
            model_factory.return_value = backend
            values = [Image.new('RGB', (1, 1))]
            batch = encode_images_with_provenance(values)
            backend.encode.assert_called_once_with(values, normalize_embeddings=True, show_progress_bar=False)
        self.assertEqual(batch.preprocessing['image_processor']['size']['height'], 224)
