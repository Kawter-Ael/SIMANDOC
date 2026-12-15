"""Search primitives, evidence selection, OCR and reranking."""
from collections import Counter
from functools import lru_cache
import hashlib
from io import BytesIO
from math import isfinite, log1p
import os
from pathlib import Path
import re
from threading import Lock
import unicodedata

import pymupdf

DEFAULT_RERANKER = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
STOP_WORDS = set('a au aux avec ce ces dans de des du en est et la le les leur ou par pour que quel quelle quels qui se sur un une the is of and for in what how'.split())
_model_lock = Lock()
_ocr_lock = Lock()


def compact(text: str, n=1200):
    """
    OBJECTIF :
    Nettoyer un texte et limiter sa longueur.

    PARAMÈTRES :
    text : texte original.
    n : nombre maximal de caractères à conserver.

    FONCTIONNEMENT :
    1. Remplacer les espaces multiples par un espace.
    2. Supprimer les espaces au début et à la fin.
    3. Conserver les n premiers caractères.

    UTILITÉ :
    Réduire la taille d'un texte avant certains traitements.

    Cette fonction est facultative.
    """

    # \s+ représente une suite d'espaces, de tabulations
    # ou de retours à la ligne.
    #
    # re.sub() remplace cette suite par un espace unique.
    #
    # strip() supprime les espaces aux extrémités.
    #
    # [:n] conserve les n premiers caractères.

    return re.sub(r'\s+', ' ', text).strip()[:n]

_TECHNICAL_CODE = re.compile(r'(?<![a-z0-9])([a-z]{1,12}(?:\s*-\s*[a-z]{1,12})*\s*-?\s*\d{1,8})(?![a-z0-9])', re.I)


def technical_codes(text):
    """Comparer les identifiants alphanumériques entiers, sans confondre leurs chiffres."""
    folded = unicodedata.normalize('NFKD', text.casefold())
    folded = ''.join(char for char in folded if not unicodedata.combining(char))
    return {re.sub(r'[\s-]+', '', match.group(1)) for match in _TECHNICAL_CODE.finditer(folded)}


# Les labels de figure ne sont pas des codes numériques (FIG-A, Figure 2).
# Une légende ancrée au début d'une ligne permet de distinguer la figure
# originale d'une question de test qui mentionne seulement sa référence.
_FIGURE_REF_PATTERN = r'\bfig(?:ure)?\.?(?:[ \t]*[-–—][ \t]*|[ \t]+)([a-z]|\d{1,4}[a-z]?)(?!\w)'
_FIGURE_REF = re.compile(_FIGURE_REF_PATTERN, re.I)
_FIGURE_CAPTION = re.compile(r'^[ \t]*' + _FIGURE_REF_PATTERN + r'[ \t]*[.:–—-][ \t]*\S', re.I | re.M)
_PAGE_REF = re.compile(r'\bpage[ \t]+(\d{1,5})\b', re.I)


def figure_references(text):
    return {match.group(1).casefold() for match in _FIGURE_REF.finditer(text)}


def figure_captions(text):
    return {match.group(1).casefold() for match in _FIGURE_CAPTION.finditer(text)}


def visual_pages(question, records):
    """None: pas de localisation; set vide: référence absente/ambiguë."""
    pages = {int(match.group(1)) for match in _PAGE_REF.finditer(question)}
    refs = figure_references(question)
    if not refs:
        return pages or None
    found = {ref: set() for ref in refs}
    for record in records:
        if record.get('type') != 'texte' or type(record.get('page')) is not int or (pages and record['page'] not in pages):
            continue
        text = record.get('content', record.get('text', ''))
        if not isinstance(text, str):
            continue
        for ref in refs.intersection(figure_captions(text)):
            found[ref].add(record['page'])
    if any(len(matches) != 1 for matches in found.values()):
        return set()
    return set.union(*found.values())


def without_visual_locators(question):
    return _PAGE_REF.sub(' ', _FIGURE_REF.sub(' ', question))


def tokens(text):
    normalized = unicodedata.normalize('NFKD', text.casefold())
    normalized = ''.join(char for char in normalized if not unicodedata.combining(char))
    words = [word for word in re.findall(r'[^\W_]+', normalized) if word not in STOP_WORDS]
    return words + sorted(technical_codes(text))

def passages(record):
    """Préserver les en-têtes avec les lignes Markdown des tableaux."""
    text = record.get('text', '')
    if record['type'] != 'tableau':
        # Garder le bloc complet quand il tient dans le budget : une référence
        # placée après une procédure ne doit pas être séparée de ses étapes.
        windows = [text[start:start + 1000].lstrip() for start in range(0, len(text), 800)]
        if len(text.strip()) <= 2200:
            windows.insert(0, text.lstrip())
        # Les lignes de tableaux intégrés au texte PDF restent lisibles même
        # quand l'extracteur de cellules a perdu les espaces.
        windows.extend(line.lstrip() for line in text.splitlines()
                       if re.search(r'\S[ \t]{2,}\S', line) and len(line.strip()) <= 1000)
        return list(dict.fromkeys(windows))
    rows = record.get('rows')
    if rows and len(rows) > 1 and isinstance(rows[0], list):
        columns = rows[0]
        return [' | '.join(f"{str(column or '').strip()}: {' '.join(str(cell).split())}"
                           for column, cell in zip(columns, row) if cell is not None and str(cell).strip())
                for row in rows[1:] if isinstance(row, list)]
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) > 2 and re.fullmatch(r'[\s|:\-]+', lines[1]):
        return [f'{lines[0]}\n{lines[1]}\n{row}' for row in lines[2:]]
    return lines

def _count_subject(question):
    normalized = unicodedata.normalize('NFKD', question.casefold())
    normalized = ''.join(char for char in normalized if not unicodedata.combining(char))
    match = re.search(r'\b(?:combien\s+de|how\s+many)\s+([^\W\d_]+)', normalized)
    return match.group(1) if match else None


def _fold(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text.casefold())
                   if not unicodedata.combining(c))


def definition_request(question):
    """Une seule définition explicite, éventuellement située dans un équipement.

    Ne pas interpréter les demandes composées, négatives ou opérationnelles.
    Le modèle d'équipement est une contrainte de portée, pas le terme à définir.
    """
    text = _fold(question).translate(str.maketrans({'‐': '-', '‑': '-', '–': '-', '−': '-'}))
    match = re.fullmatch(
        r"\s*(?:que signifie|que veut dire|quel est le role (?:de|du|d['’])|"
        r"quelle est la signification (?:de|du|d['’]))\s*"
        r"(?:le code\s+|le terme\s+|l['’]alerte\s+)?"
        r"([a-z][a-z0-9-]{1,23})(?:\s+dans\s+(?:le\s+|la\s+|l['’])?"
        r"([a-z][a-z0-9-]*(?:\s+\d{1,8})?))?\s*\??\s*", text)
    if not match:
        return None
    term, scope = match.groups()
    # Aucun alias inventé. Les sigles et codes sont comparés intégralement.
    if '-' in term or any(c.isdigit() for c in term):
        codes = technical_codes(term)
        if len(codes) != 1 or re.sub(r'[\s-]+', '', term) not in codes:
            return None
        term = next(iter(codes))
    if scope:
        codes = technical_codes(scope)
        if len(codes) != 1 or re.sub(r'[\s-]+', '', scope) not in codes:
            return None
        scope = next(iter(codes))
    return term, scope


def question_bank(text):
    """Reconnaître un jeu de questions, pas une preuve de réponse."""
    folded = _fold(text)
    return bool(re.search(r'\bjeu de questions\s+(?:de (?:test|evaluation|validation)|pour le rag)\b', folded)
                or (re.search(r'(?:^|\|)\s*question\s*:', folded)
                    and re.search(r'source\s*attendue\s*:', folded))
                or (re.search(r'(?m)^\s*(?:q|t)\d{1,4}\s{2,}[^\n]*\?', folded)
                    and 'source attendue' in folded))


def definition_rows(text, term, kind):
    """Extraire des lignes complètes dont la clé et l'en-tête sont explicites.

    Les valeurs restent littérales. Une colonne inconnue/conditionnelle n'est
    jamais ignorée. Les questions d'évaluation ne sont pas des définitions.
    """
    if question_bank(text):
        return []
    alarm_headers = {
        ('code', 'niveau', 'observation', 'action de diagnostic'),
        ('code', 'etat', 'signification pour le simulateur', 'reponse documentaire'),
        ('code', 'niveau', 'signification', 'action de diagnostic'),
    }
    glossary_headers = {('terme', 'definition / verification'), ('terme', 'definition'),
                        ('acronyme', 'definition'), ('sigle', 'definition')}
    def header_key(value):
        return ' '.join(_fold(value).split())
    def make_row(headers, values, original):
        if len(values) != len(headers) or not all(values):
            return None
        if headers not in alarm_headers | glossary_headers:
            return None
        key = values[0]
        normalized = _fold(key).strip()
        if headers in alarm_headers:
            normalized = re.sub(r'[\s-]+', '', normalized)
            if normalized != term or normalized not in technical_codes(key):
                return None
            # Ne projeter aucune consigne d'intervention dans une définition.
            meaning = values[2]
            if '?' in meaning:
                return None
            answer = f'{key.strip()} signifie {meaning.strip().rstrip(".")}.'
        else:
            if normalized != term or '?' in values[1]:
                return None
            meaning = values[1]
            answer = original.strip()
        return {'answer': answer, 'meaning': meaning, 'row': original.strip()}
    output = []
    header = None
    for line in text.splitlines():
        if not line.strip():
            continue
        if kind == 'tableau':
            fields = [field.partition(':') for field in line.split('|')]
            if not all(sep and value.strip() for _, sep, value in fields):
                continue
            headers = tuple(header_key(key) for key, _, _ in fields)
            # Les exports PDF concatènent parfois les espaces des en-têtes.
            headers = tuple(next((known for group in alarm_headers | glossary_headers
                                  for known in group if known.replace(' ', '') == h.replace(' ', '')), h)
                            for h in headers)
            values = [value.strip() for _, _, value in fields]
        else:
            columns = re.split(r'[ \t]{2,}', line.strip())
            keys = tuple(header_key(col) for col in columns)
            if keys in alarm_headers | glossary_headers:
                header = keys
                continue
            if header is None:
                continue
            if len(columns) != len(header):
                header = None
                continue
            headers, values = header, columns
        row = make_row(headers, values, line)
        if row:
            output.append(row)
    return output


def anchor_terms(question):
    """Identifiants et acronymes explicites, jamais les chiffres isolés."""
    lookup = definition_request(question)
    if lookup:
        return {lookup[0]}
    return technical_codes(question) | {word.casefold() for word in
        re.findall(r'(?<!\w)[A-Z][A-Z0-9]{2,}(?!\w)', question)}


def passage_anchors(text):
    return technical_codes(text) | set(tokens(text))


def procedure_step_count(text):
    """Longest consecutive numbered run; a section heading alone is not a procedure."""
    numbers = [int(m.group(1)) for m in re.finditer(
        r'(?m)(?:^|(?<=[.!?])\s+)[ \t]*(\d{1,2})[.)]\s+\S', text)]
    # The second alternative is the column layout of a PDF table.
    column_numbers = [int(m.group(1)) for m in re.finditer(r'(?m)^[ \t]*(\d{1,2})[ \t]{2,}\S', text)]
    def longest(values):
        best = length = 0
        previous = None
        for number in values:
            length = length + 1 if previous is not None and number == previous + 1 else 1
            best = max(best, length)
            previous = number
        return best
    return max(longest(numbers), longest(column_numbers))


def best_passage(question, record):
    terms = set(tokens(question))
    anchors = anchor_terms(question)
    subject = _count_subject(question) if record['type'] == 'tableau' else None
    procedure = bool(re.search(r'\b(?:etapes?|procedure|steps?|protocole)\b',
                               ' '.join(tokens(question))))
    lookup = definition_request(question)
    def priority(value):
        found = anchors & passage_anchors(value)
        first = value.split('|', 1)[0] if record['type'] == 'tableau' else re.split(r'[ \t]{2,}', value, maxsplit=1)[0]
        key = anchors & passage_anchors(first)
        steps = procedure_step_count(value) if procedure else 0
        row = bool(record['type'] == 'tableau' or '\n' not in value and re.search(r'\S[ \t]{2,}\S', value))
        explicit_row = bool(lookup and definition_rows(value, lookup[0], record['type']))
        return (explicit_row, not question_bank(value) if lookup or procedure else True,
                bool(subject and subject in tokens(value)), len(found),
                bool(lookup and lookup[1] and lookup[1] in technical_codes(value)),
                steps if procedure else 0, bool(row and key) if not procedure else False,
                len(terms.intersection(tokens(value))), -len(value))
    return max(passages(record), key=priority, default='')


@lru_cache(maxsize=128)
def _ocr(image_bytes, language, tessdata):
    from PIL import Image

    with Image.open(BytesIO(image_bytes)) as source:
        source.thumbnail((1800, 1800))
        image = source.convert('RGB')
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, image.width, image.height, image.tobytes(), False)
    pdf = pixmap.pdfocr_tobytes(language=language, tessdata=tessdata)
    with pymupdf.open(stream=pdf, filetype='pdf') as recognized:
        return recognized[0].get_text().strip()

def extract_image_text(images, language='fra+eng', limit=8):
    """Enrichit les images sans modifier les fichiers source ni les points."""
    if not re.fullmatch(r'[a-zA-Z0-9_]+(?:\+[a-zA-Z0-9_]+)*', language):
        raise ValueError('Utilisez des codes de langue Tesseract, par exemple fra+eng.')
    tessdata = os.environ.get('TESSDATA_PREFIX')
    if images and limit:
        tessdata = pymupdf.get_tessdata(tessdata)
        missing = [code for code in language.split('+')
                   if not (Path(tessdata) / f'{code}.traineddata').is_file()]
        if missing:
            raise RuntimeError('Données OCR manquantes : ' + ', '.join(missing))
    with _ocr_lock:
        return [dict(image, text=_ocr(image['bytes'], language, tessdata), extraction='ocr',
                     ocr_language=language) for image in images[:limit]]

def keyword_search(question, records, top_k):
    """BM25 sur les extraits actifs. Aucun nouvel index Qdrant n'est nécessaire."""
    if not records or not (query := set(tokens(question))):
        return []
    counts = [Counter(tokens(record.get('text', ''))) for record in records]
    average = sum(map(Counter.total, counts)) / len(records) or 1
    frequencies = Counter(term for counts_by_term in counts for term in query.intersection(counts_by_term))
    scored = []
    for record, counts_by_term in zip(records, counts):
        norm = 1.2 * (0.25 + 0.75 * counts_by_term.total() / average)
        score = sum(log1p((len(records) - frequencies[term] + .5) / (frequencies[term] + .5))
                    * 2.2 * counts_by_term[term] / (norm + counts_by_term[term])
                    for term in sorted(query.intersection(counts_by_term)))
        if score:
            scored.append({key: record[key] for key in ('id', 'page', 'type', 'document_id')} | {'score': score})
    scored.sort(key=lambda hit: (-hit['score'], hit['page'], hit['id']))
    return [dict(hit, rank=rank) for rank, hit in enumerate(scored[:top_k], 1)]

def search_tables(question, tables, top_k):
    """Classer les lignes, puis garder la meilleure ligne de chaque tableau."""
    rows = [dict(table, id=f"{table['id']}:{index}", text=content)
            for table in tables for index, content in enumerate(passages(table), 1)]
    by_id = {row['id']: row['text'] for row in rows}
    distinct = {}
    hits = keyword_search(question, rows, len(rows))
    lookup = definition_request(question)
    if lookup:
        hits.sort(key=lambda hit: not bool(definition_rows(by_id[hit['id']], lookup[0], 'tableau')))
    subject = _count_subject(question)
    if subject:
        # Un identifiant d'équipement ne doit pas masquer la ligne qui nomme l'objet compté.
        hits.sort(key=lambda hit: subject not in tokens(by_id[hit['id']]))
    for hit in hits:
        table_id = hit['id'].rsplit(':', 1)[0]
        distinct.setdefault(table_id, dict(hit, id=table_id, extrait=by_id[hit['id']]))
    return [dict(hit, rank=rank) for rank, hit in enumerate(list(distinct.values())[:top_k], 1)]

def fuse_rrf(text_hits, visual_hits, k=60, *, keyword_hits=(), by_element=False):
    """
    OBJECTIF :
    Fusionner les résultats des recherches textuelle et visuelle.

    RRF signifie Reciprocal Rank Fusion.

    PARAMÈTRES :
    text_hits : résultats de recherche textuelle.
    visual_hits : résultats de recherche visuelle.
    k : constante utilisée dans le calcul du score.
    keyword_hits : classement lexical facultatif.
    by_element : utiliser l'identifiant de l'extrait plutôt que la page.

    FORMULE :
    RRF = somme(1 / (k + rang))

    APPLICATION DANS MAINTIDOC_SAN :

    BGE-M3 permet de rechercher des textes.
    CLIP permet de rechercher des images.

    RRF fusionne les classements obtenus.

    La fusion est réalisée au niveau des pages
    afin de réunir les figures et leurs explications.
    """

    # Dictionnaire des scores RRF.
    # Chaque clé correspond à un document et une page.

    totals = {}

    # Dictionnaire mémorisant les sources de recherche
    # ayant contribué au score d'une page.

    contributors = {}
    exemplars = {}

    # Parcourt les résultats de chaque modalité.
    #
    # Premier passage : recherche textuelle.
    # Deuxième passage : recherche visuelle.

    for source, hits in [
        ('texte', text_hits),
        ('visuel', visual_hits),
        ('mots-clés', keyword_hits),
    ]:

        # Évite de compter plusieurs fois une même page
        # à l'intérieur d'un seul classement.

        pages_seen = set()

        # Parcourt les résultats de la recherche actuelle.

        for hit in hits:

            # Identifie la page par le couple :
            # (document_id, page).
            #
            # Cela permet de distinguer la page 5
            # de deux documents différents.

            key = (
                hit.get('document_id'),
                hit['id'] if by_element else hit['page']
            )

            # Si la page est déjà comptabilisée
            # pour cette modalité, on l'ignore.

            if key in pages_seen:
                continue

            # Mémorise la page.

            pages_seen.add(key)
            exemplars.setdefault(key, hit)

            # Calcule la contribution RRF.
            #
            # totals.get(key, 0) récupère le score déjà
            # calculé pour cette page, ou zéro.
            #
            # hit['rank'] représente le rang du résultat.
            #
            # Plus le rang est petit, plus la contribution
            # au score RRF est importante.

            totals[key] = (
                totals.get(key, 0)
                + 1.0 / (k + hit['rank'])
            )

            # Enregistre l'origine de cette contribution.
            #
            # Exemple :
            # sources = ['texte', 'visuel']

            contributors.setdefault(
                key, []
            ).append(source)

    # Prépare la liste finale des pages classées.

    result = []

    # Trie les pages selon leur score RRF.
    #
    # Le signe moins permet un classement décroissant :
    # le score le plus élevé apparaît en premier.

    for (document_id, reference), score in sorted(
        totals.items(),
        key=lambda item: -item[1]
    ):

        # Crée un enregistrement du résultat fusionné.

        hit = exemplars[document_id, reference]
        row = {
            'page': hit['page'],
            'rrf': score,
            'sources': sorted(
                contributors[document_id, reference]
            )
        }

        # Ajoute l'identifiant du document lorsqu'il existe.

        if document_id is not None:
            row['document_id'] = document_id
        if by_element:
            row.update(id=reference, type=hit['type'], rank=len(result) + 1)

        # Ajoute le résultat à la liste finale.

        result.append(row)

    # Retourne les pages classées selon leur score RRF.
    #
    # IMPORTANT :
    # Cette fonction ne calcule pas d'embeddings.
    # Elle combine des résultats déjà classés.

    return result

@lru_cache(maxsize=1)
def _reranker(model):
    from sentence_transformers import CrossEncoder

    device = os.environ.get('MAINTIDOC_RERANK_DEVICE', 'cpu')
    local = os.environ.get('MAINTIDOC_RERANK_DOWNLOAD') != '1'
    return CrossEncoder(model, device=device, max_length=384, local_files_only=local)

def rerank(question, hits, records, model=None, limit=16):
    """Réévalue les passages lisibles, en conservant les emplacements des images sans OCR."""
    model = model or os.environ.get('MAINTIDOC_RERANKER', DEFAULT_RERANKER)
    pairs = [(i, best_passage(question, records[hit['id']])) for i, hit in enumerate(hits[:limit])]
    pairs = [(i, content) for i, content in pairs if content.strip()]
    if not pairs:
        return list(hits)
    with _model_lock:
        from torch.nn import Sigmoid

        scores = _reranker(model).predict(
            [(question, passage) for _, passage in pairs], batch_size=4, show_progress_bar=False,
            activation_fn=Sigmoid())
    scored = [dict(hits[i], rerank_score=float(score)) for (i, _), score in zip(pairs, scores, strict=True)]
    if not all(isfinite(hit['rerank_score']) for hit in scored):
        raise ValueError('Le reranker a renvoyé un score non fini.')
    result = list(hits)
    for (i, _), hit in zip(pairs, sorted(scored, key=lambda hit: -hit['rerank_score'])):
        result[i] = hit
    return result

def select_evidence(question, hits, records, *, max_chars=3600, max_images=2, max_proofs=6,
                    min_rerank=0.5, min_text_cosine=0.35, min_image_cosine=0.2):
    """Sélectionner des extraits pertinents sous budgets et éliminer les doublons."""
    evidence, images, seen = [], [], set()
    text_signatures = []
    terms = set(tokens(question))
    for hit in hits:
        if len(evidence) >= max_proofs:
            break
        record = records[hit['id']]
        image = record['type'] == 'image'
        score = hit.get('rerank_score')
        excerpt = best_passage(question, record)
        cosine = hit.get('dense_score', -1)
        if score is not None and score < min_rerank and not (image and cosine >= min_image_cosine) and not (anchor_terms(question) & passage_anchors(excerpt)):
            continue
        if score is None and not terms.intersection(tokens(excerpt)) and cosine < (
                min_image_cosine if image else min_text_cosine):
            continue
        if (image and len(images) >= max_images) or (not image and max_chars <= 0):
            continue
        content = excerpt[:max_chars]
        fingerprint = ('image', hashlib.sha256(record['bytes']).hexdigest()) if image else (
            'texte', tuple(tokens(content)))
        if fingerprint in seen or (not image and not content.strip()):
            continue
        if not image:
            signature = set(fingerprint[1])
            if signature and any(len(signature & previous) / len(signature | previous) >= 0.9
                                 for previous in text_signatures):
                continue
            text_signatures.append(signature)
        seen.add(fingerprint)
        max_chars -= len(content)
        proof = {key: record.get(key) for key in ('id', 'page', 'type', 'document_id', 'document',
                                                 'content_ref', 'content_sha256', 'bbox',
                                                 'generation', 'source_pdf', 'source_sha256',
                                                 'extraction', 'ocr_language')}
        proof['content'] = content or 'Image originale.'
        evidence.append(proof)
        if image:
            images.append(record)
    return evidence, images
