"""Régressions isolées des localisations visuelles explicites."""
import unittest
from core.retrieval.search import figure_references, figure_captions, visual_pages, without_visual_locators


class VisualScopeTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {'page': 2, 'type': 'texte', 'text': 'La topologie utilise deux fabrics indépendantes.\n\nFIG-A — Schéma de topologie redondante'},
            {'page': 3, 'type': 'texte', 'text': 'FIG-B — Organisation logique des contrôleurs et des disques'},
            {'page': 7, 'type': 'texte', 'text': 'T03 Quels chemins relient APP-01 ? Page 2 ; FIG-A'},
            {'page': 7, 'type': 'tableau', 'text': 'FIG-A — Question de contrôle'},
            {'page': 2, 'type': 'image', 'text': None},
        ]

    def test_exact_caption_not_test_question(self):
        for question in ('Explique la figure FIG-A.', 'Explique la figure A.', 'Que montre FIG-A ?'):
            self.assertEqual(visual_pages(question, self.records), {2})
        self.assertEqual(figure_captions('T03 Page 2 ; FIG-A'), set())
        self.assertEqual(figure_captions('FIG-A'), set())
        self.assertEqual(visual_pages('Explique FIG-B.', self.records), {3})

    def test_missing_conflicting_and_ambiguous_labels(self):
        self.assertEqual(visual_pages('Explique FIG-Z.', self.records), set())
        self.assertEqual(visual_pages('Explique FIG-A de la page 3.', self.records), set())
        duplicate = self.records + [{'page': 4, 'type': 'texte', 'text': 'FIG-A — Autre légende'}]
        self.assertEqual(visual_pages('Explique FIG-A.', duplicate), set())
        self.assertEqual(visual_pages('Explique FIG-A de la page 2.', duplicate), {2})

    def test_explicit_page_and_no_locator(self):
        self.assertEqual(visual_pages('Montre le schéma de la page 2.', self.records), {2})
        self.assertIsNone(visual_pages('Que signifie EV-11 ?', self.records))
        self.assertEqual(figure_references('Figure 12'), {'12'})
        self.assertNotEqual(figure_references('Figure 1'), figure_references('Figure 12'))
        self.assertIn('APP-01', without_visual_locators('Quels chemins relient APP-01 sur FIG-A page 2 ?'))


if __name__ == '__main__':
    unittest.main()
