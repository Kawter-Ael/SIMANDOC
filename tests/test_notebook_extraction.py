from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from embedding_models import extract_for_index
from core.document_processing import EXPORT_DIR, SOURCE_SHA256, InvalidNotebookExport, load_notebook_extraction
from vector_store import DocumentStore


class NotebookExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filename = 'Manuel_Maintenance_SAN_Projet_Integrateur.pdf'
        root = Path(__file__).resolve().parents[1] / 'docs'
        cls.pdf = (root / 'DOC' / cls.filename).read_bytes()
        cls.export_pdf = (root / 'test_fixtures' / cls.filename).read_bytes()

    def verified_export_pdf(self):
        self.assertEqual(sha256(self.export_pdf).hexdigest(), SOURCE_SHA256,
                         'La fixture PDF ne correspond plus à la source de l’export du notebook.')
        return self.export_pdf

    def test_first_index_uses_export_and_second_skips_extraction_and_encoding(self):
        pdf = self.verified_export_pdf()
        extractor = Mock(wraps=extract_for_index)
        text_encoder = Mock(side_effect=lambda values: [[1.0, 0.0]] * len(values))
        image_encoder = Mock(side_effect=lambda values: [[0.0, 1.0]] * len(values))
        with TemporaryDirectory() as directory, patch('rag_core.pymupdf.open') as pdf_open:
            store = DocumentStore(root=directory, vector_path=Path(directory) / 'qdrant')
            try:
                first, reused = store.index(pdf, self.filename, extractor,
                                            text_encoder, image_encoder)
                self.assertFalse(reused)
                self.assertEqual(first['counts'], {'text': 15, 'images': 6})
                records = json.loads(store.resolve(first['content_ref']).read_text('utf-8'))
                ids = {item['id']: item['notebook_element_id'] for item in records}
                self.assertEqual(ids['P02-TEXT'], 'page_02_text')
                self.assertEqual(ids['P07-TAB03'], 'p07_table_03')
                self.assertEqual(ids['P01-IMG01'], 'p01_image_01')
                extractor.reset_mock()
                text_encoder.reset_mock()
                image_encoder.reset_mock()
                second, reused = store.index(pdf, self.filename, extractor,
                                             text_encoder, image_encoder)
                self.assertTrue(reused)
                self.assertEqual(first, second)
                extractor.assert_not_called()
                text_encoder.assert_not_called()
                image_encoder.assert_not_called()
                pdf_open.assert_not_called()
            finally:
                store.close()

    def test_different_pdf_uses_normal_extractor(self):
        modified = self.pdf + b'\n'
        with patch('rag_core.parse_pdf', return_value=([], [], [])) as parse:
            self.assertEqual(extract_for_index(modified, self.filename), ([], [], []))
        parse.assert_called_once_with(modified, self.filename)

    def test_invalid_export_falls_back(self):
        with patch('embedding_models.load_notebook_extraction',
                   side_effect=InvalidNotebookExport('tables.json incomplet')):
            with patch('rag_core.parse_pdf', return_value=([], [], [])) as parse:
                with self.assertLogs('embedding_models', level='WARNING') as logs:
                    extract_for_index(self.pdf, self.filename)
        self.assertIn('tables.json incomplet', logs.output[0])
        parse.assert_called_once_with(self.pdf, self.filename)

    def test_missing_or_modified_files_are_rejected(self):
        pdf = self.verified_export_pdf()
        for relative in ('tables.json', 'images/p01_image_01.png'):
            with self.subTest(file=relative), TemporaryDirectory() as directory:
                copied = Path(directory) / 'exports'
                copied.mkdir()
                for name in ('texts.json', 'tables.json', 'images.json'):
                    shutil.copyfile(EXPORT_DIR / name, copied / name)
                shutil.copytree(EXPORT_DIR / 'images', copied / 'images')
                path = copied / relative
                original = path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(InvalidNotebookExport, path.name):
                    load_notebook_extraction(pdf, self.filename, export_dir=copied)
                path.write_bytes(original + b' ')
                with self.assertRaisesRegex(InvalidNotebookExport, path.name):
                    load_notebook_extraction(pdf, self.filename, export_dir=copied)
