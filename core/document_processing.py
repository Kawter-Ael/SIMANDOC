"""Extraction PDF, utilisation des exports et préparation des documents."""


# 1. Imports et configuration
from __future__ import annotations

import hashlib
import io
import json
import logging
from pathlib import Path, PureWindowsPath

from PIL import Image
import pymupdf

from storage_config import NOTEBOOK_EXPORT_DIR

logger = logging.getLogger(__name__)

EXPORT_DIR = NOTEBOOK_EXPORT_DIR
SOURCE_SHA256 = 'fc86ff40b4c76320f4c7c2490c483515c5cc2d86c2bd970d94b31d5622443beb'
# tables.json has no PDF hash. Pin all three JSON files together to the
# audited source PDF, so a mixed or partially regenerated export is rejected.
EXPORT_HASHES = {
    'texts.json': 'e6bbe49713613f2116f2a51e927388ee8e7fb538731c53cdd843d8964a51f3d9',
    'tables.json': 'dcb76e39b89acf5757eea7748d01cc2d43b4b03ed45d3420a4ef81318c433a30',
    'images.json': 'a91f92bbbc0daf2827b38859d8421bf21d3411553b9d8802c55863c5be299701',
}


# 2. Lecture des documents PDF
# parse_pdf ouvre le document depuis ses octets, puis parcourt les pages.

# 3. Extraction multimodale
# La même fonction attribue les identifiants et extrait textes, tableaux et images.

def parse_pdf(data: bytes, source: str):
    """
    OBJECTIF :
    Extraire les textes, les tableaux et les images d'un PDF.

    PARAMÈTRES :
    data : contenu binaire du PDF.
    source : nom ou référence du document.

    RETOUR :
    Trois listes :
    - texts : textes extraits.
    - tables : tableaux extraits.
    - images : images extraites.

    Chaque élément est accompagné de métadonnées.

    IMPORTANT :
    Cette fonction prépare les données.
    Elle ne calcule pas les embeddings.
    Elle ne stocke pas les données dans Qdrant.
    """

    # --------------------------------------------------------
    # ÉTAPE 1 : OUVERTURE DU PDF
    # --------------------------------------------------------

    # pymupdf.open() ouvre le document PDF.
    #
    # stream=data :
    # Nous utilisons directement les octets du PDF.
    #
    # filetype='pdf' :
    # Nous indiquons que le document est un PDF.
    #
    # Cette méthode permet notamment de traiter un fichier
    # téléchargé depuis une interface Streamlit.

    doc = pymupdf.open(stream=data, filetype='pdf')

    # Calcule l'empreinte du PDF.
    #
    # [:12] conserve seulement les 12 premiers caractères
    # pour disposer d'un identifiant court.
    #
    # Cette empreinte courte facilite la traçabilité,
    # mais ne garantit pas une unicité absolue.

    digest = sha256(data)[:12]

    # Création de trois listes initialement vides.
    #
    # texts : contiendra les textes.
    # tables : contiendra les tableaux.
    # images : contiendra les images.

    texts, tables, images = [], [], []

    # --------------------------------------------------------
    # ÉTAPE 2 : PARCOURIR LES PAGES
    # --------------------------------------------------------

    # enumerate(doc) parcourt les pages du PDF.
    #
    # page_index correspond à l'indice de la page.
    # page correspond à l'objet représentant cette page.

    for page_index, page in enumerate(doc):

        # Les indices Python commencent à zéro.
        # On ajoute 1 pour obtenir le numéro réel de la page.

        p = page_index + 1

        # ----------------------------------------------------
        # ÉTAPE 3 : EXTRACTION DU TEXTE
        # ----------------------------------------------------

        # get_text('text') extrait le texte disponible.
        #
        # sort=True essaie d'organiser le texte selon
        # l'ordre de lecture.
        #
        # strip() supprime les espaces inutiles
        # au début et à la fin.

        text = page.get_text('text', sort=True).strip()

        # Vérifie si du texte a été trouvé.

        if text:

            # Ajoute le texte et ses métadonnées
            # à la liste texts.
            #
            # id : identifiant de l'élément.
            # page : numéro de page.
            # type : nature de l'élément.
            # text : contenu textuel.
            # document : nom ou référence du PDF.
            # sha : empreinte courte du PDF.

            texts.append({
                'id': f'P{p:02d}-TEXT',
                'page': p,
                'type': 'texte',
                'text': text,
                'document': source,
                'sha': digest
            })

        # ----------------------------------------------------
        # ÉTAPE 4 : EXTRACTION DES TABLEAUX
        # ----------------------------------------------------

        # try permet de tenter l'extraction.
        #
        # Si une erreur apparaît, except permet de continuer
        # l'exécution sans arrêter tout le programme.

        try:

            # Recherche les tableaux présents dans la page.

            found = page.find_tables()

            # Parcourt les tableaux trouvés.
            #
            # enumerate(..., 1) commence le compteur à 1.
            #
            # j représente le numéro du tableau.
            # table représente le tableau courant.

            for j, table in enumerate(found.tables, 1):

                # Extrait le contenu du tableau.
                #
                # rows contient les lignes et leurs cellules.

                rows = table.extract()

                # Nettoie les valeurs du tableau.
                #
                # Chaque cellule est convertie en texte.
                #
                # str(v or '') permet de remplacer
                # une valeur vide ou fausse par une chaîne vide.
                #
                # strip() supprime les espaces inutiles.

                clean = [
                    [str(v or '').strip() for v in row]
                    for row in rows
                ]

                # Si le tableau ne contient aucune ligne,
                # on passe au tableau suivant.

                if not clean:
                    continue

                # Construction d'un dictionnaire
                # représentant le tableau.
                #
                # text contient une représentation textuelle.
                #
                # rows conserve la structure des cellules.
                #
                # Cette représentation textuelle pourra
                # ensuite être utilisée par BGE-M3.

                record = {
                    'id': f'P{p:02d}-TAB{j:02d}',
                    'page': p,
                    'type': 'tableau',
                    'text': '\n'.join(
                        ' | '.join(r) for r in clean
                    ),
                    'rows': clean,
                    'document': source,
                    'sha': digest
                }

                # Ajoute le tableau à la liste tables.

                tables.append(record)

        except Exception:

            # Certains PDF possèdent des tableaux complexes
            # que PyMuPDF ne parvient pas à détecter.
            #
            # Le programme continue malgré une erreur.
            #
            # Limite :
            # L'erreur n'est pas enregistrée dans un journal.

            pass  # Certains PDF ne se prêtent pas au détecteur de tableaux.

        # ----------------------------------------------------
        # ÉTAPE 5 : EXTRACTION DES IMAGES
        # ----------------------------------------------------

        # Crée un ensemble pour mémoriser les références
        # des images déjà rencontrées sur la page.

        seen = set()

        # get_images(full=True) recherche les images
        # incorporées à la page du PDF.
        #
        # j représente le numéro de l'occurrence.
        # info contient les informations de l'image.

        for j, info in enumerate(page.get_images(full=True), 1):

            # Récupère la référence interne de l'image.
            #
            # xref permet à PyMuPDF d'identifier
            # un objet image dans le document.

            xref = info[0]

            # Si cette référence a déjà été rencontrée
            # sur la page, on ignore cette occurrence.

            if xref in seen:
                continue

            # Ajoute la référence à l'ensemble seen.

            seen.add(xref)

            try:

                # Extrait l'image à partir de son xref.

                item = doc.extract_image(xref)

                # item['image'] récupère les octets de l'image.
                #
                # io.BytesIO() permet de les manipuler
                # directement en mémoire.
                #
                # Image.open() ouvre l'image avec Pillow.
                #
                # convert('RGB') la convertit en trois
                # canaux : rouge, vert et bleu.

                im = Image.open(
                    io.BytesIO(item['image'])
                ).convert('RGB')

                # Filtre les petites images.
                #
                # Les images dont la largeur est inférieure
                # à 120 pixels ou la hauteur inférieure
                # à 85 pixels sont ignorées.
                #
                # Objectif probable :
                # Écarter les petites icônes et décorations.
                #
                # Limite :
                # Un petit schéma utile pourrait être ignoré.

                if im.width < 120 or im.height < 85:
                    continue

                # Crée un tampon mémoire vide
                # pour enregistrer l'image en PNG.

                buffer = io.BytesIO()

                # Convertit et enregistre l'image
                # dans le tampon mémoire.

                im.save(buffer, format='PNG')

                # Récupère les octets de l'image PNG.

                img_bytes = buffer.getvalue()

                # Ajoute l'image et ses métadonnées
                # à la liste images.
                #
                # bytes contient les données réelles de l'image.
                #
                # width et height indiquent ses dimensions.
                #
                # document et sha permettent sa traçabilité.

                images.append({
                    'id': f'P{p:02d}-IMG{j:02d}',
                    'page': p,
                    'type': 'image',
                    'bytes': img_bytes,
                    'width': im.width,
                    'height': im.height,
                    'document': source,
                    'sha': digest
                })

            except Exception:

                # Si une erreur survient pendant l'extraction
                # d'une image, on passe à la suivante.

                continue

    # --------------------------------------------------------
    # ÉTAPE 6 : FIN DE L'EXTRACTION
    # --------------------------------------------------------

    # Ferme le document PDF après son traitement.

    doc.close()

    # Retourne les trois listes d'informations extraites.
    #
    # À ce stade :
    #
    # - Les textes sont dans texts.
    # - Les tableaux sont dans tables.
    # - Les images sont dans images.
    #
    # Chaque élément contient ses métadonnées.
    #
    # Aucun vecteur n'est encore créé ni stocké dans Qdrant.

    return texts, tables, images


# 4. Prétraitement documentaire

def _prepare_for_index(extraction, origin, splitter):
    """Découper les textes et tableaux et indiquer la provenance de chaque élément."""
    texts, tables, images = extraction
    def split(records):
        result = []
        for record in records:
            chunks = splitter.split_text(record['text'])
            for i, chunk in enumerate(chunks, 1):
                item = dict(record, text=chunk, extraction_origin=origin)
                if len(chunks) > 1:
                    item['id'] += f'-C{i:03d}'
                result.append(item)
        return result
    return split(texts), split(tables), [dict(image, extraction_origin=origin) for image in images]


# 5. Exploitation des exports du notebook

def load_notebook_extraction(pdf, filename, *, export_dir=EXPORT_DIR):
    """Return application records, or None for a PDF outside this export."""
    digest = hashlib.sha256(pdf).hexdigest()
    if digest != SOURCE_SHA256:
        return None

    bundles = {}
    for name, expected in EXPORT_HASHES.items():
        try:
            raw = (export_dir / name).read_bytes()
        except OSError as error:
            raise InvalidNotebookExport(f'Export illisible : {name}') from error
        if hashlib.sha256(raw).hexdigest() != expected:
            raise InvalidNotebookExport(f'Empreinte incorrecte : {name}')
        bundles[name] = json.loads(raw)

    def record(item, element_id, kind):
        return {'id': element_id, 'page': item['page'], 'type': kind,
                'document': filename, 'sha': digest[:12],
                'notebook_element_id': item['element_id']}

    texts, tables, images = [], [], []
    for item in bundles['texts.json']:
        text = item['text'].strip()
        if text:
            texts.append(dict(record(item, f"P{item['page']:02d}-TEXT", 'texte'), text=text))

    for item in bundles['tables.json']:
        number = int(item['element_id'].rsplit('_', 1)[1])
        rows = [[str(value or '').strip() for value in row] for row in item['rows']]
        text = '\n'.join(' | '.join(row) for row in rows)
        tables.append(dict(record(item, f"P{item['page']:02d}-TAB{number:02d}", 'tableau'),
                           text=text, rows=rows))

    seen = set()
    for item in bundles['images.json']:
        name = PureWindowsPath(item['image_path']).name
        try:
            raw = (export_dir / 'images' / name).read_bytes()
        except OSError as error:
            raise InvalidNotebookExport(f'Image originale illisible : {name}') from error
        if hashlib.sha256(raw).hexdigest() != item['image_sha256']:
            raise InvalidNotebookExport(f'Empreinte incorrecte pour l’image : {name}')

        occurrence = (item['page'], item['xref'])
        if occurrence in seen:
            continue
        seen.add(occurrence)
        with Image.open(io.BytesIO(raw)) as original:
            if original.width < 120 or original.height < 85:
                continue
            image = original.convert('RGB')
            output = io.BytesIO()
            image.save(output, format='PNG')
        number = int(item['element_id'].rsplit('_', 1)[1])
        images.append(dict(record(item, f"P{item['page']:02d}-IMG{number:02d}", 'image'),
                           bytes=output.getvalue(), width=image.width, height=image.height))
    return texts, tables, images


# 6. Validation et intégrité
# Le chargeur vérifie les empreintes du PDF et des exports, et lit les images
# sous le répertoire d'export à partir du seul nom de fichier.

class InvalidNotebookExport(ValueError):
    """The notebook export no longer matches the verified bundle."""


def sha256(data: bytes) -> str:
    """
    OBJECTIF :
    Calculer l'empreinte SHA-256 d'un document.

    PARAMÈTRE :
    data : contenu du document sous forme d'octets.

    RETOUR :
    Une chaîne hexadécimale représentant son empreinte.

    UTILITÉ DANS MAINTIDOC_SAN :
    Reconnaître un document et détecter les modifications
    de son contenu.

    IMPORTANT :
    SHA-256 n'est pas un modèle d'embedding.
    Il ne représente pas le sens sémantique du document.
    """

    # hashlib.sha256(data) calcule l'empreinte.
    # hexdigest() retourne sa représentation hexadécimale.
    return hashlib.sha256(data).hexdigest()


# 7. Mécanismes de repli

def extract_for_index(pdf, filename):
    """Préparer les éléments à indexer à partir de l'export ou du PDF."""
    return _extract_for_index(pdf, filename, load_notebook_extraction, parse_pdf, logger)


def _extract_for_index(pdf, filename, load_export, parse_document, log):
    from llama_index.core.node_parser import SentenceSplitter

    try:
        extraction = load_export(pdf, filename)
    except InvalidNotebookExport as error:
        log.warning('Export du notebook ignoré : %s. Reprise depuis le PDF.', error)
        extraction = None
    if extraction is None:
        extraction = parse_document(pdf, filename)
        origin = 'pymupdf'
    else:
        origin = 'notebook'
    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)
    return _prepare_for_index(extraction, origin, splitter)
