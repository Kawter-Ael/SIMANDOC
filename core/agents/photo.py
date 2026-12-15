"""Local image intake. Similarity and OCR are hypotheses, never PDF citations."""
from io import BytesIO
import re
from PIL import Image, ImageOps
from core.retrieval.search import technical_codes, extract_image_text
from core.security import guard_question


def inspect_photo(raw, store, document, verify):
    """Read-only local OCR + scoped CLIP. No image or OCR sent to an API."""
    if not raw or len(raw) > 10 * 1024**2:
        raise ValueError('Image vide ou supérieure à 10 Mo.')
    verify()
    with Image.open(BytesIO(raw)) as source:
        if source.format not in {'PNG', 'JPEG'} or source.width * source.height > 24_000_000:
            raise ValueError('Format ou dimensions non autorisés.')
        source = ImageOps.exif_transpose(source)
        source.thumbnail((1600, 1600))
        rgb = source.convert('RGB')
        out = BytesIO()
        rgb.save(out, 'PNG')
    normalized = out.getvalue()
    errors = []
    try:
        ocr = extract_image_text([{'bytes': normalized}], limit=1)[0]['text']
        guard_question(ocr)
    except (ValueError, RuntimeError, OSError):
        ocr = ''
        errors.append('OCR indisponible ou contenu suspect ignoré.')
    matches = []
    with store.snapshot():
        if not any(d['document_id'] == document['document_id'] and d['generation'] == document['generation']
                   for d in store.documents()):
            raise ValueError('Génération documentaire modifiée.')
        texts, tables, images = store.load(document['document_id'])
        # Ne garder que les identifiants visibles dans l'OCR ET présents dans le PDF.
        known = set().union(*(technical_codes(r.get('text', '')) for r in [*texts, *tables]))
        codes = sorted(technical_codes(ocr) & known)[:5]
        try:
            if images:
                from core.retrieval.embeddings import encode_images_or_query
                hits = store.search('images', encode_images_or_query([rgb])[0], [document['document_id']], 3)
                by_id = {r['id']: r for r in images}
                matches = [{'page': by_id[h['id']]['page'], 'score': round(float(h['score']), 3)}
                           for h in hits if h['id'] in by_id]
        except (ValueError, RuntimeError, OSError, ImportError):
            errors.append('Recherche CLIP indisponible.')
    verify()
    return {'codes': codes, 'matches': matches, 'warnings': errors}


def photo_question(question, report):
    """Only document-matched alphanumeric identifiers; no arbitrary OCR prompt."""
    codes = [code for code in report['codes'] if re.fullmatch(r'[a-z0-9]+', code)]
    question = question.strip()
    if not codes:
        return question  # Similarity alone cannot establish a fault.
    if not question:
        return 'Quelle est la signification du code ' + codes[0].upper() + ' ?' if len(codes) == 1 else ('Quelle est la signification des codes ' + ', '.join(codes).upper() + ' ?')
    return question + '\nIdentifiants à vérifier dans le document : ' + ', '.join(codes).upper() + '.'
