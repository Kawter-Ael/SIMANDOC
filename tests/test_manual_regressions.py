"""Régressions de citations et passages, sans appel à un modèle."""

import unittest

from core.rag import validate_citations, verify_answer_passages


class ManualEvidenceTests(unittest.TestCase):
    def check(self, answer, evidence, citations=None):
        response = {'status': 'answered', 'answer': answer,
                    'citations': citations if citations is not None else [{'id': evidence['id'], 'page': evidence['page']}]}
        return verify_answer_passages(response, [evidence])

    def test_user_reported_pdf_table_count_and_forged_values(self):
        # Extrait fourni dans le diagnostic utilisateur, indépendant du PDF de test SAN-LAB.
        table = {'id': 'P01-TAB01', 'page': 1, 'type': 'tableau',
                 'content': 'Élément: Disques | Valeurdedémonstration: 12disques:D01àD12'}
        for answer in ('12 disques : D01 à D12.', '12 disques: D01 a D12',
                       'Disques                           12 disques : D01 à D12.'):
            with self.subTest(answer=answer):
                self.assertIsNotNone(self.check(answer, table)[0][1])
        self.assertIsNotNone(self.check('12 disques.', table)[0][1])
        for answer in ('13 disques : D01 à D12.', '12 disques : D01 à D13.',
                       '12 disques : D01 à D12 et un disque supplémentaire.'):
            with self.subTest(answer=answer):
                self.assertIsNone(self.check(answer, table)[0][1])
        self.assertIsNone(self.check('12 disques : D01 à D12.', table,
                                     [{'id': 'P01-TAB01', 'page': 2}])[0][1])
        self.assertIsNone(self.check('12 disques : D01 à D12.', table, [])[0][1])
        self.assertFalse(validate_citations({'citations': [{'id': 'FAUX', 'page': 1}]}, [table])[0][1])

    def test_reference_table_count_in_words_preserves_identifiers(self):
        table = {'id': 'P01-TAB01', 'page': 1, 'type': 'tableau',
                 'content': 'Élément: Contrôleurs | Valeurdedémonstration: Deuxcontrôleurs:AetB'}
        for answer in ('2 contrôleurs.', 'Deux contrôleurs : A et B.'):
            self.assertIsNotNone(self.check(answer, table)[0][1])
        for answer in ('3 contrôleurs.', 'Deux contrôleurs : A et C.', 'Deux contrôleurs : A à B.'):
            self.assertIsNone(self.check(answer, table)[0][1])

    def test_inventory_sentence_requires_same_equipment_quantity_and_members(self):
        proof = {'id': 'P02-TEXT', 'page': 2, 'type': 'texte', 'content':
                 'Le SAN-LAB 2000 est une baie de stockage fictive à deux contrôleurs (A et B).'}
        for answer in ('Le SAN-LAB 2000 possède deux contrôleurs (A et B).',
                       'Le SAN-LAB 2000 possède 2 contrôleurs.'):
            self.assertIsNotNone(self.check(answer, proof)[0][1])
        for answer in ('Le SAN-LAB 3000 possède deux contrôleurs (A et B).',
                       'Le SAN-LAB 2000 possède 2000 contrôleurs.',
                       'Le SAN-LAB 2000 possède trois contrôleurs (A et B).',
                       'Le SAN-LAB 2000 possède deux contrôleurs (A et C).',
                       'Le SAN-LAB 2000 ne possède pas deux contrôleurs (A et B).'):
            self.assertIsNone(self.check(answer, proof)[0][1])
        for prefix in ('Si autorisé, ', 'Au moins ', 'Sans vérification, '):
            changed = dict(proof, content=prefix + proof['content'])
            self.assertIsNone(self.check('Le SAN-LAB 2000 possède deux contrôleurs (A et B).', changed)[0][1])

    def test_concise_inventory_answer_from_declarative_text(self):
        # Même structure que la page 2 du manuel, sans identifiant codé en dur.
        for equipment, number, members in [('SAN-LAB 2000', 'deux', 'A et B'),
                                            ('BAIE-X 740', 'deux', 'B et C')]:
            proof = {'id': 'P02-TEXT', 'page': 2, 'type': 'texte', 'content':
                     f'Le {equipment} est une baie de stockage fictive à {number} contrôleurs ({members}).'}
            numeric = {'deux': '2', 'trois': '3'}[number]
            for answer in (f'{number.capitalize()} contrôleurs.', f'{numeric} contrôleurs ({members}).',
                           f'{number.capitalize()} contrôleurs : {members}.',
                           f'Le {equipment} possède {numeric} contrôleurs.'):
                with self.subTest(answer=answer):
                    self.assertIsNotNone(self.check(answer, proof)[0][1])
            for answer in ('2000 contrôleurs.', '4 contrôleurs.', f'{number} contrôleurs (A et Z).',
                           f'Le BAIE-Z 999 possède {numeric} contrôleurs.',
                           f'{number} contrôleurs supplémentaires.'):
                self.assertIsNone(self.check(answer, proof)[0][1])
            self.assertIsNone(self.check(f'{numeric} contrôleurs.', proof,
                                         [{'id': proof['id'], 'page': 3}])[0][1])

    def test_inventory_projection_rejects_ambiguous_and_conditional_sources(self):
        source = {'id': 'P02-TEXT', 'page': 2, 'type': 'texte',
                  'content': 'Le BAIE-X 740 possède deux contrôleurs (A et B).'}
        for content in ('Le BAIE-X 740 ne possède pas deux contrôleurs.',
                        'Le BAIE-X 740 possède au moins deux contrôleurs.',
                        'Le BAIE-X 740 possède deux contrôleurs si autorisé.',
                        'Le BAIE-X 740 possède deux contrôleurs\nsi autorisé.',
                        'Le BAIE-X 740 est une baie comparée à deux contrôleurs.',
                        'Le BAIE-X 740 a perdu deux contrôleurs.',
                        'Le BAIE-X 740 possède deux contrôleurs ?'):
            self.assertIsNone(self.check('2 contrôleurs.', dict(source, content=content))[0][1])
        for content in ('Le BAIE-X 740 possède trois contrôleurs.',
                        'Le BAIE-Y 741 possède deux contrôleurs.',
                        'Le BAIE-X 740 possède deux contrôleurs (A et C).'):
            other = dict(source, id='P03-TEXT', page=3, content=content)
            response = {'status': 'answered', 'answer': '2 contrôleurs.', 'citations':
                        [{'id': 'P02-TEXT', 'page': 2}, {'id': 'P03-TEXT', 'page': 3}]}
            self.assertIsNone(verify_answer_passages(response, [source, other])[0][1])

    def test_alternate_alarm_table_headers_preserve_complete_values(self):
        row = 'Code: AL-01 | Etat: Orange | Signification pour le simulateur: Chemin FC degrade | Reponse documentaire: Verifier DIAG-FC-01 et FIG-02'
        text = ('Code        Etat        Signification pour le simulateur        Reponse documentaire\n'
                'AL-01        Orange        Chemin FC degrade        Verifier DIAG-FC-01 et FIG-02\n'
                'AL-02        Orange        Disque en pre-alerte        Consulter FIG-03 et DISC-02')
        answer = ('AL-01 signifie Chemin FC dégradé.\nNiveau d’alerte : Orange.\n'
                  'Réponse documentaire : Vérifier DIAG-FC-01 et FIG-02.')
        for kind, content in [('tableau', row), ('texte', text)]:
            proof = {'id': 'P05-E', 'page': 5, 'type': kind, 'content': content}
            self.assertTrue(all(support for _, support in self.check(answer, proof)))
            for wrong in ('AL-01 signifie Chemin FC non dégradé.', 'AL-01 : Rouge.',
                          'AL-02 signifie Chemin FC dégradé.',
                          'AL-01 : Orange.\nRéponse documentaire : Vérifier DIAG-FC-02 et FIG-02.',
                          'AL-01 : Orange.\nRéponse documentaire : Vérifier DIAG-FC-01.'):
                self.assertTrue(any(support is None for _, support in self.check(wrong, proof)))
            self.assertTrue(any(support is None for _, support in self.check(answer, proof,
                                [{'id': proof['id'], 'page': 4}])))
        extra = {'id': 'P05-E', 'page': 5, 'type': 'tableau', 'content': row + ' | Condition: si autorisé'}
        self.assertIsNone(self.check('AL-01 signifie Chemin FC dégradé.', extra)[0][1])

    def test_counts_in_text_citation_require_complete_table_line(self):
        proof = {'id': 'P01-TEXT', 'page': 1, 'type': 'texte', 'content':
                 'Caractéristiques de référence\n  Contrôleurs                       Deux contrôleurs : A et B\n'
                 ' Disques                           12 disques : D01 à D12'}
        for answer in ('12 disques : D01 à D12.', '2 contrôleurs.', 'Contrôleurs : Deux contrôleurs : A et B.'):
            self.assertIsNotNone(self.check(answer, proof)[0][1])
        for answer in ('13 disques : D01 à D12.', '12 disques : D01 à D13.', '3 contrôleurs.',
                       'Disques : Deux contrôleurs : A et B.'):
            self.assertIsNone(self.check(answer, proof)[0][1])
        changed = dict(proof, content='Disques       12 disques : D01 à D12 si autorisé')
        self.assertIsNone(self.check('12 disques.', changed)[0][1])

    def test_real_ev12_sentence_wrapped_by_pdf_is_checked_whole(self):
        proof = {'id': 'P06-TEXT', 'page': 6, 'type': 'texte', 'content':
                 'Le code EV-12 signale une capacité libre inférieure au seuil pédagogique de 15 %. Il convient de\n\n'
                 'comparer la tendance de capacité, les volumes concernés et les politiques de conservation avant toute\n\n'
                 'proposition.'}
        response = ('Le code EV-12 signale une capacité libre inférieure au seuil pédagogique de 15 %. '
                    'Il convient de comparer la tendance de capacité, les volumes concernés et les politiques de conservation avant toute proposition.')
        self.assertTrue(all(support is not None for _, support in self.check(response, proof)))
        changed = response.replace('inférieure', 'supérieure')
        self.assertTrue(any(support is None for _, support in self.check(changed, proof)))
        self.assertIsNone(self.check('Il convient de comparer uniquement la tendance de capacité.', proof)[0][1])

    def test_negation_and_accents_in_real_san_lab_manual_passage(self):
        # Page 4 du PDF docs/DOC/Manuel_Maintenance_SAN_Projet_Integrateur.pdf.
        proof = {'id': 'P04-TEXT', 'page': 4, 'type': 'texte',
                 'content': 'Aucun type de protection RAID n’est prescrit.'}
        self.assertIsNotNone(self.check('Aucun type de protection RAID n’est prescrit.', proof)[0][1])
        self.assertIsNone(self.check('Un type de protection RAID est prescrit.', proof)[0][1])
        proof['content'] = 'État des contrôleurs.'
        self.assertIsNotNone(self.check('Etat des controleurs.', proof)[0][1])
        self.assertIsNone(self.check('État des disques.', proof)[0][1])

    def test_real_san_fc_alert_passage_rejects_changed_code_and_value(self):
        # Page 6 du manuel SAN-FC 3000 indexé, vérifiée dans le PDF source.
        proof = {'id': 'P06-TEXT', 'page': 6, 'type': 'texte',
                 'content': 'Le code EV-13 indique qu’un disque mérite une vérification.'}
        self.assertIsNotNone(self.check('Le code EV-13 indique qu’un disque mérite une vérification.', proof)[0][1])
        self.assertIsNone(self.check('Le code EV-11 indique qu’un disque mérite une vérification.', proof)[0][1])
        self.assertIsNone(self.check('Le code EV-13 indique que 12 disques méritent une vérification.', proof)[0][1])

    def test_alert_table_cells_require_exact_code_and_complete_value(self):
        proof = {'id': 'P04-TAB01', 'page': 4, 'type': 'tableau',
                 'content': 'Code: EV11 - | Niveau: Orange | Observation: CheminFCdégradé | Actiondediagnostic: DIAGFC02 - -'}
        for answer in ('EV-11 : Orange.\nChemin FC dégradé.',
                       'EV11 : Orange.\nCheminFCdegrade.'):
            with self.subTest(answer=answer):
                self.assertTrue(all(support is not None for _, support in self.check(answer, proof)))
        for answer in ('EV-12 : Orange.', 'EV-11 : Rouge.', 'Chemin FC non dégradé.',
                       'EV-11 : Orange et rouge.', 'Le code EV-11 est toujours orange.'):
            with self.subTest(answer=answer):
                self.assertTrue(any(support is None for _, support in self.check(answer, proof)))
        self.assertTrue(any(support is None for _, support in self.check(
            'EV-11 : Orange.', proof, [{'id': 'P04-TAB01', 'page': 5}])))
        conditional = dict(proof, content=proof['content'] + ' | Condition: si validé')
        self.assertIsNone(self.check('EV-11 : Orange.', conditional)[0][1])
        negative = dict(proof, content='Code: EV11 | Niveau: Orange | Observation: Ne pas intervenir')
        self.assertIsNone(self.check('intervenir.', negative)[0][1])
        other = dict(proof, id='P04-TAB02', content='Code: EV12 | Niveau: Rouge | Observation: Capacité faible')
        response = {'status': 'answered', 'answer': 'EV-11 : Orange.\nEV-12 : Rouge.\nCapacité faible.',
                    'citations': [{'id': 'P04-TAB01', 'page': 4}, {'id': 'P04-TAB02', 'page': 4}]}
        self.assertIsNone(verify_answer_passages(response, [proof, other])[-1][1])

    def test_code_observation_attribution_requires_exact_code_and_value(self):
        proof = {'id': 'P04-TAB01', 'page': 4, 'type': 'tableau',
                 'content': 'Code: EV11 - | Niveau: Orange | Observation: CheminFCdégradé | Actiondediagnostic: DIAGFC02 - -'}
        for answer in ('EV-11 indique un chemin FC dégradé.',
                       'Le code EV-11 signifie un chemin FC dégradé.',
                       'EV‑11 indique un chemin FC dégradé.'):
            self.assertIsNotNone(self.check(answer, proof)[0][1])
        for answer in ('EV-12 indique un chemin FC dégradé.',
                       'EV-11 indique un chemin FC non dégradé.',
                       'EV-11 indique toujours un chemin FC dégradé.',
                       'EV-11 indique Orange.', 'EV-11 ne signifie pas un chemin FC dégradé.'):
            self.assertIsNone(self.check(answer, proof)[0][1])

    def test_compound_observation_level_and_procedure_require_same_code(self):
        proof = {'id': 'P04-TAB01', 'page': 4, 'type': 'tableau',
                 'content': 'Code: EV11 - | Niveau: Orange | Observation: CheminFCdégradé | Actiondediagnostic: DIAGFC02 - -'}
        answer = ('Le code EV-11 signifie « Chemin FC dégradé » et son niveau d’alerte est Orange. '
                  'La procédure de diagnostic associée est DIAG-FC-02.')
        self.assertTrue(all(support for _, support in self.check(answer, proof)))
        for old, new in (('EV-11', 'EV-12'), ('Orange', 'Rouge'), ('dégradé', 'non dégradé'),
                         ('DIAG-FC-02', 'DIAG-CAP-02')):
            self.assertTrue(any(support is None for _, support in self.check(answer.replace(old, new), proof)))
        self.assertIsNone(self.check('La procédure de diagnostic associée est DIAG-FC-02.', proof)[0][1])

    def test_labelled_action_requires_exact_value_and_unique_row(self):
        proof = {'id': 'P04-TAB01', 'page': 4, 'type': 'tableau',
                 'content': 'Code: EV11 - | Niveau: Orange | Observation: CheminFCdégradé | Actiondediagnostic: DIAGFC02 - -'}
        self.assertIsNotNone(self.check('Action de diagnostic : DIAG-FC-02.', proof)[0][1])
        self.assertIsNone(self.check('Action de diagnostic : DIAG-FC-03.', proof)[0][1])
        other = dict(proof, id='P04-TAB02', content=proof['content'].replace('EV11', 'EV12'))
        response = {'status': 'answered', 'answer': 'Action de diagnostic : DIAG-FC-02.',
                    'citations': [{'id': proof['id'], 'page': 4}, {'id': other['id'], 'page': 4}]}
        self.assertIsNone(verify_answer_passages(response, [proof, other])[0][1])

    def test_pdf_text_table_and_separately_cited_procedure_title(self):
        table = {'id': 'P04-TEXT', 'page': 4, 'type': 'texte', 'content':
                 'Code        Niveau        Observation       Action de diagnostic\n'
                 'EV-11       Orange        Chemin FC dégradé       DIAG-FC-02\n'
                 'EV-12       Rouge         Capacité faible        DIAG-CAP-02'}
        title = {'id': 'P05-TEXT', 'page': 5, 'type': 'texte', 'content':
                 'DIAG-FC-02 : perte ou dégradation d’un chemin'}
        response = {'status': 'answered', 'answer':
                    'EV-11 signifie Chemin FC dégradé.\nNiveau d’alerte : Orange.\n'
                    'Procédure de diagnostic associée : DIAG-FC-02 – perte ou dégradation d’un chemin.',
                    'citations': [{'id': 'P04-TEXT', 'page': 4}, {'id': 'P05-TEXT', 'page': 5}]}
        self.assertTrue(all(support for _, support in verify_answer_passages(response, [table, title])))
        for old, new in (('EV-11 signifie', 'EV-12 signifie'), ('Orange', 'Rouge'),
                         ('DIAG-FC-02 –', 'DIAG-CAP-02 –'), ('perte ou dégradation', 'perte sans dégradation')):
            changed = dict(response, answer=response['answer'].replace(old, new))
            self.assertTrue(any(support is None for _, support in verify_answer_passages(changed, [table, title])))
        self.assertTrue(any(support is None for _, support in verify_answer_passages(
            dict(response, citations=[{'id': 'P04-TEXT', 'page': 4}]), [table, title])))
        extra = dict(table, content=table['content'].replace('Action de diagnostic', 'Action de diagnostic       Condition')
                     .replace('DIAG-FC-02\n', 'DIAG-FC-02       Si autorisé\n'))
        self.assertTrue(any(support is None for _, support in verify_answer_passages(response, [extra, title])))

    def test_numbered_procedure_pdf_columns_accept_only_same_complete_steps(self):
        proof = {'id': 'P05-TEXT', 'page': 5, 'type': 'texte', 'content':
                 'DIAG-FC-02 : perte ou dégradation d’un chemin\n\n'
                 ' 1            Relever équipement et code EV-11                        Heure, capture, identifiant\n\n'
                 ' 2             Consulter les chemins de l’hôte                                 Actifs / dégradés\n\n'
                 ' 3           Examiner les journaux des fabrics                           Ports et erreurs FC'}
        answer = ('1. Relever équipement et code EV-11 Heure, capture, identifiant\n'
                  '2. Consulter les chemins de l’hôte Actifs / dégradés\n'
                  '3. Examiner les journaux des fabrics Ports et erreurs FC')
        self.assertTrue(all(support for _, support in self.check(answer, proof)))
        lines = answer.splitlines()
        for altered in (answer.replace('EV-11', 'EV-12'), answer.replace('Actifs / dégradés', 'Actifs'),
                        answer.replace('Consulter', 'Ne pas consulter'), '\n'.join(reversed(lines)),
                        '\n'.join((lines[0], lines[2])), answer.replace('2. Consulter', '3. Consulter')):
            with self.subTest(altered=altered):
                self.assertTrue(any(support is None for _, support in self.check(altered, proof)))
        self.assertTrue(any(support is None for _, support in self.check(answer, proof, [])))
        self.assertTrue(any(support is None for _, support in self.check(answer, proof,
                             [{'id': 'P05-TEXT', 'page': 6}])))

    def test_numbered_controls_with_complete_parenthesized_results(self):
        proof, _ = self._reported_procedure()
        answer = ('1. Relever équipement et code EV‑11 (Heure, capture, identifiant).\n'
                  '2. Consulter les chemins de l’hôte (Actifs / dégradés).')
        self.assertTrue(all(support is not None for _, support in self.check(answer, proof)))
        for altered in (answer.replace('identifiant', 'autre identifiant'),
                        answer.replace('Actifs / dégradés', 'Actifs'),
                        answer.replace('EV‑11', 'EV‑12'),
                        answer.replace('Consulter', 'Ne pas consulter')):
            self.assertTrue(any(support is None for _, support in self.check(altered, proof)))

    def test_numbered_procedure_does_not_combine_distinct_lists(self):
        proof = {'id': 'P05-TEXT', 'page': 5, 'type': 'texte', 'content':
                 'Procédure A\n1   Consulter le journal A\n2   Noter le résultat A\n'
                 'Procédure B\n1   Consulter le journal B\n2   Noter le résultat B'}
        result = self.check('1. Consulter le journal A\n2. Noter le résultat B', proof)
        self.assertTrue(all(support is None for _, support in result))

    def test_numbered_procedure_preserves_condition_and_punctuation(self):
        proof = {'id': 'P05-TEXT', 'page': 5, 'type': 'texte', 'content':
                 '1   Consulter le journal. Si autorisé, noter le résultat.\n2   Demander une validation.'}
        answer = '1. Consulter le journal. Si autorisé, noter le résultat.\n2. Demander une validation.'
        self.assertTrue(all(support for _, support in self.check(answer, proof)))
        self.assertIsNone(self.check('1. Consulter le journal.', proof)[0][1])
        self.assertIsNone(self.check('1. Consulter le journal. Noter le résultat.', proof)[0][1])

    def _reported_procedure(self):
        # Lignes et en-tête du diagnostic utilisateur, page 5.
        proof = {'id': 'P05-TEXT', 'page': 5, 'type': 'texte', 'content':
                 'DIAG-FC-02 : perte ou dégradation d’un chemin\n\n'
                 ' Étape       Contrôle                                            Résultat à noter\n\n'
                 ' 1            Relever équipement et code EV-11                        Heure, capture, identifiant\n\n'
                 ' 2             Consulter les chemins de l’hôte                                 Actifs / dégradés\n\n'
                 ' 3           Examiner les journaux des fabrics                           Ports et erreurs FC\n\n'
                 ' 4           Comparer zoning et WWPN approuvés                       Écart documentaire\n\n'
                 ' 5             Faire valider toute intervention                          Responsable et décision'}
        answer = ('Étape 1 : Relever équipement et code EV-11. '
                  'Étape 2 : Consulter les chemins de l’hôte. '
                  'Étape 3 : Examiner les journaux des fabrics. '
                  'Étape 4 : Comparer zoning et WWPN approuvés. '
                  'Étape 5 : Faire valider toute intervention.')
        return proof, answer

    def test_reported_five_labelled_steps(self):
        proof, answer = self._reported_procedure()
        claims = self.check(answer, proof)
        self.assertEqual(len(claims), 5)
        self.assertTrue(all(support is not None for _, support in claims))
        self.assertTrue(all(support[0] == ('P05-TEXT', 5) for _, support in claims))
        self.assertTrue(all(support is not None for _, support in
                            self.check(answer.replace('. Étape', '.\nÉtape'), proof)))

    def test_labelled_controls_reject_modified_or_reordered_content(self):
        proof, answer = self._reported_procedure()
        for changed in (answer.replace('EV-11', 'EV-12'),
                        answer.replace('Consulter', 'Ne pas consulter'),
                        answer.replace('WWPN approuvés', 'WWPN'),
                        answer.replace('Étape 3 : Examiner les journaux des fabrics. ', ''),
                        answer.replace('Étape 4', 'Étape 2'),
                        answer + ' Étape 6 : Modifier le zoning.'):
            with self.subTest(changed=changed):
                self.assertTrue(any(support is None for _, support in self.check(changed, proof)))
        self.assertTrue(all(support is None for _, support in self.check(answer, proof, [])))
        self.assertTrue(all(support is None for _, support in self.check(answer, proof,
                            [{'id': 'P05-TEXT', 'page': 6}])))

    def test_control_projection_only_for_explicit_observation_column(self):
        proof, answer = self._reported_procedure()
        for altered in (proof['content'].replace('Résultat à noter', 'Condition'),
                        proof['content'].replace('Heure, capture, identifiant', 'Si autorisé seulement'),
                        proof['content'].replace('Actifs / dégradés', 'Avant toute action'),
                        proof['content'].replace('Écart documentaire', 'Écart documentaire     Condition')):
            with self.subTest(altered=altered):
                self.assertTrue(any(support is None for _, support in self.check(answer,
                                    dict(proof, content=altered))))


if __name__ == '__main__':
    unittest.main()
