"""Créer un PDF fictif local, sans utiliser les documents du projet."""
from pathlib import Path
import pymupdf


def main():
    output = Path(__file__).with_name('demo-san.pdf')
    if output.exists():
        raise SystemExit(f'Fichier déjà présent, conservé : {output}')
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(50, 50, 550, 750),
        'SIMANDOC - DOCUMENT DE DEMONSTRATION FICTIF\n\n'
        'La baie fictive DEMO-01 possède deux chemins de stockage, A et B.\n'
        'Le voyant orange indique un état à vérifier, sans diagnostic automatique.\n\n'
        'Procédure pédagogique :\n'
        '1. Relever le message affiché.\n'
        '2. Consulter les journaux autorisés.\n'
        '3. Demander une validation humaine avant toute intervention.\n\n'
        'Ce document inventé ne décrit aucun équipement réel.',
        fontsize=11,
    )
    doc.save(output)
    doc.close()
    print(f'PDF fictif créé : {output}')


if __name__ == '__main__':
    main()
