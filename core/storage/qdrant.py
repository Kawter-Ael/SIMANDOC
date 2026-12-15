"""Stockage Qdrant, provenance documentaire et réutilisation des vecteurs."""

# 1. Configuration
import atexit
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
import threading
import uuid
from uuid import UUID

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient, models

# La configuration partagée résout les chemins depuis la racine historique.
from .config import INDEX_CONFIG, SCHEMA_VERSION, data_root, qdrant_path, qdrant_server_url

COLLECTIONS = {'text': 'maintidoc_text', 'images': 'maintidoc_images'}


# 2. Connexion à Qdrant
# Le registre sélectionne un client unique par chemin canonique ou URL serveur.
# DocumentStore ouvre et ferme le client sous son verrou.

_instances = {}
_instances_lock = threading.Lock()


def get_store():
    """Imported module survives Streamlit reruns; one client per canonical path."""
    root = data_root()
    path = qdrant_path(root)
    server_url = qdrant_server_url()
    with _instances_lock:
        key = server_url or str(path).casefold()
        if key not in _instances or _instances[key].closed:
            if any(not s.closed and s.root == root and (s.vector_path != path or s.server_url != server_url) for s in _instances.values()):
                raise StorageError('Cette racine documentaire est déjà ouverte avec un autre chemin Qdrant.')
            _instances[key] = DocumentStore(root, path, server_url=server_url)
        elif _instances[key].root != root:
            raise StorageError('Un même stockage Qdrant ne peut pas utiliser deux racines documentaires.')
        return _instances[key]


def close_stores():
    for store in list(_instances.values()):
        store.close()


def get_local_storage():
    """Reuse the local singleton and persist a NEW empty catalog before any upsert.

    The protected constructor already holds the native lock and refuses unknown
    non-empty stores without a manifest. Existing catalogs are not rewritten here.
    """
    store = get_store()
    with store.snapshot():
        if not store.manifest_path.exists():
            atomic_json(store.manifest_path, store.manifest)
    return store


# 3. Gestion des collections
# L’inspection affiche les caractéristiques réelles et limite les détails
# aux générations actives. DocumentStore vérifie la compatibilité à l’indexation.

def collection_summary(store) -> 'list[dict]':
    rows = []
    with store.snapshot():
        for kind, name in COLLECTIONS.items():
            if not store.client.collection_exists(name):
                rows.append({'Collection': name, 'État': 'Absente', 'Points': 0,
                             'Dimension': None, 'Distance': None})
                continue
            info = store.client.get_collection(name)
            vectors = info.config.params.vectors
            rows.append({'Collection': name, 'État': 'Accessible',
                'Points': store.client.count(name, exact=True).count,
                'Dimension': vectors.size if isinstance(vectors, models.VectorParams) else None,
                'Distance': vectors.distance.value if isinstance(vectors, models.VectorParams) else 'Vecteurs nommés'})
    return rows


def inspect_points(store, collection: 'str', vectors=False, offset=None, *, generations=None):
    if collection not in COLLECTIONS.values():
        raise SafeStorageError('Collection non autorisée.')
    with store.snapshot():
        active = [d['generation'] for d in store.documents()
                  if generations is None or d['generation'] in generations]
        if not active or not store.client.collection_exists(collection):
            return [], None
        points, next_offset = store.client.scroll(collection, scroll_filter=store._filter(active),
            limit=20, offset=offset, with_payload=True, with_vectors=vectors)
        rows = [{'id': str(p.id), 'payload': p.payload} for p in points]
        if vectors:
            for row, point in zip(rows, points):
                row['vector'] = point.vector
        return rows, next_offset


# 4. Indexation documentaire
# L’écriture atomique publie le catalogue une fois les points et leur provenance
# vérifiés. DocumentStore associe les preuves aux points et à leur génération.

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


# 5. Provenance des embeddings
# Les profils décrivent les encodeurs. Les empreintes relient PDF, preuves,
# entrées d’encodage et manifestes aux générations documentaires.

UNKNOWN = 'inconnue'


@dataclass(frozen=True)
class EncodedBatch:
    vectors: object
    revision: str
    preprocessing: dict
    normalize: bool


@dataclass(frozen=True)
class EncoderProfile:
    revision: str
    preprocessing: dict
    normalize: bool
    dimension: int


def digest(data):
    return sha256(data).hexdigest()


def entry_digest(entry):
    return digest(json.dumps(entry, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8'))


def encoder_input(value):
    if isinstance(value, str):
        return {'format': 'utf-8', 'sha256': digest(value.encode('utf-8'))}
    return {'format': 'RGB', 'size': list(value.size), 'sha256': digest(value.tobytes())}


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert('RGB')


def extraction_snapshot(document, records, resolve):
    proofs = {}
    for record in records:
        proof_id = record['id']
        if proof_id in proofs:
            raise ValueError(f'Identifiant de preuve dupliqué : {proof_id}')
        proofs[proof_id] = {
            'page': record['page'], 'type': record['type'],
            'origin': record.get('extraction_origin', UNKNOWN),
            'notebook_element_id': record.get('notebook_element_id'),
            'content_ref': record['content_ref'],
            'content_sha256': digest(resolve(record['content_ref']).read_bytes()),
        }
    return {
        'pdf_sha256': document['sha256'],
        'pipeline': {key: document['config'].get(key, UNKNOWN)
                     for key in ('extraction', 'chunking', 'pymupdf', 'llama-index-core')},
        'records_sha256': digest(resolve(document['content_ref']).read_bytes()),
        'proofs': proofs,
    }


def verify_manifest(document, records, resolve):
    """Load and verify the sidecar; older generations have neither field."""
    if 'provenance_ref' not in document and 'provenance_sha256' not in document:
        return None
    raw = resolve(document['provenance_ref']).read_bytes()
    if digest(raw) != document['provenance_sha256']:
        raise ValueError('Empreinte de provenance.json incorrecte')
    manifest = json.loads(raw)
    if (manifest['schema_version'] not in (1, 2) or manifest['generation'] != document['generation']
            or manifest['document_id'] != document['document_id']):
        raise ValueError('En-tête du manifeste de provenance incohérent')
    extraction = extraction_snapshot(document, records, resolve)
    snapshot = json.loads(resolve(manifest['extraction_ref']).read_bytes())
    if snapshot != extraction or manifest['extraction'] != extraction:
        raise ValueError('Provenance des preuves extraites incohérente')
    embeddings = manifest['embeddings']
    if embeddings.keys() != extraction['proofs'].keys():
        raise ValueError('Manifeste de provenance incomplet')
    for record in records:
        proof_id = record['id']
        item = embeddings[proof_id]
        if record['type'] == 'image':
            expected = encoder_input(read_rgb(resolve(record['content_ref'])))
            model = document['config']['image_model']
        else:
            expected = encoder_input(record['text'])
            model = document['config']['text_model']
        vector = item['vector']
        if manifest['schema_version'] == 2 and not re.fullmatch(r'[0-9a-f]{64}', vector['file_sha256']):
            raise ValueError(f'Empreinte du fichier vectoriel invalide : {proof_id}')
        if manifest['schema_version'] == 1 and 'file_sha256' in vector:
            raise ValueError(f'Version du fichier vectoriel incohérente : {proof_id}')
        if (item['input'] != expected or item['model'] != model
                or not isinstance(item['revision'], str) or not item['revision']
                or not isinstance(item['preprocessing'], dict) or not item['preprocessing']
                or item['normalize'] not in (True, False, UNKNOWN)
                or type(vector['dimension']) is not int or vector['dimension'] <= 0
                or vector['dtype'] != 'float32' or not math.isfinite(vector['l2_norm'])
                or vector['l2_norm'] <= 0 or not isinstance(item['point_id'], str)
                or not re.fullmatch(r'[0-9a-f]{64}', vector['sha256_float32_le'])):
            raise ValueError(f'Provenance incohérente : {proof_id}')
    return embeddings


sha256_digest = digest


# 6. Réutilisation des embeddings
# Les candidats proviennent des générations déjà publiées. La lecture du .npy
# et la compatibilité du profil sont contrôlées avant de réutiliser un vecteur.

def vector_path(folder, point_id):
    return folder / 'vectors' / f'{UUID(point_id)}.npy'


def save_vector(folder, point_id, vector):
    path = vector_path(folder, point_id)
    path.parent.mkdir(exist_ok=True)
    with path.open('xb') as handle:
        np.save(handle, vector.astype('<f4', copy=False), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    return digest(path.read_bytes())


def read_vector(folder, entry):
    spec = entry['vector']
    raw = vector_path(folder, entry['point_id']).read_bytes()
    if digest(raw) != spec['file_sha256']:
        raise ValueError('Empreinte du fichier vectoriel incorrecte')
    vector = np.load(io.BytesIO(raw), allow_pickle=False)
    if (not isinstance(vector, np.ndarray) or vector.dtype != np.dtype('<f4')
            or vector.shape != (spec['dimension'],)
            or not np.isfinite(vector).all()
            or digest(vector.tobytes()) != spec['sha256_float32_le']
            or not np.isclose(np.linalg.norm(vector.astype(np.float64)), spec['l2_norm'],
                              rtol=1e-9, atol=0)):
        raise ValueError('Vecteur original incohérent')
    return vector


def candidate_entries(documents, pdf_sha256, resolve):
    candidates = {}
    for doc in documents:
        try:
            if doc['sha256'] != pdf_sha256 or doc['status'] != 'ready' or 'provenance_ref' not in doc:
                continue
            if digest(resolve(doc['source_pdf']).read_bytes()) != pdf_sha256:
                continue
            path = resolve(doc['content_ref'])
            records = json.loads(path.read_bytes())
            entries = verify_manifest(doc, records, resolve)
            for record in records:
                entry = entries[record['id']]
                if 'file_sha256' in entry['vector']:
                    key = record['id'], record['page'], record['type']
                    candidates.setdefault(key, []).append((path.parent, entry))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
            continue
    return candidates


def _known(value):
    if isinstance(value, dict):
        return bool(value) and all(_known(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_known(item) for item in value)
    return value is not None and value != UNKNOWN


def compatible_vector(candidates, record, input_ref, model, profile):
    if (profile is None or not isinstance(profile.revision, str)
            or not re.fullmatch(r'[0-9a-f]{40}', profile.revision)
            or type(profile.dimension) is not int or profile.dimension <= 0
            or type(profile.normalize) is not bool or not _known(profile.preprocessing)):
        return None
    key = record['id'], record['page'], record['type']
    for folder, entry in candidates.get(key, ()):
        if (entry['input'] != input_ref or entry['model'] != model
                or entry['revision'] != profile.revision
                or entry['preprocessing'] != profile.preprocessing
                or entry['normalize'] is not profile.normalize
                or entry['vector']['dimension'] != profile.dimension):
            continue
        if profile.normalize and not np.isclose(entry['vector']['l2_norm'], 1.0, atol=1e-5, rtol=0):
            continue
        try:
            return read_vector(folder, entry)
        except (OSError, ValueError, TypeError, EOFError):
            continue
    return None


class StorageError(RuntimeError):
    pass


class SafeStorageError(StorageError):
    """An actionable message suitable for display to the user."""


class DocumentStore:

    # 7. Recherche vectorielle
    # Les filtres limitent la recherche aux générations actives sélectionnées.

    def _filter(self, generations):
        return models.Filter(must=[models.FieldCondition(
            key='generation', match=models.MatchAny(any=list(generations)))])

    def search(self, kind, vector, document_ids, top_k, config=None):
        with self.lock:
            selected = [self.manifest['documents'][i] for i in document_ids]
            if not selected:
                return []
            if any(d['config'] != (config or INDEX_CONFIG) for d in selected):
                raise StorageError('Configuration modifiée : réindexation requise avant recherche.')
            name = COLLECTIONS[kind]
            if not self.client.collection_exists(name):
                return []
            if not any(d['counts'][kind] for d in selected):
                return []
            hits = self.client.query_points(name, query=np.asarray(vector).tolist(),
                query_filter=self._filter([d['generation'] for d in selected]),
                limit=top_k, with_payload=True).points
            return [{'id': h.payload['element_id'], 'page': h.payload['page'],
                     'type': h.payload['type'], 'document_id': h.payload['document_id'],
                     'rank': rank, 'score': float(h.score)} for rank, h in enumerate(hits, 1)]

    # 8. Gestion documentaire
    # Le catalogue et son historique permettent d’activer les documents et
    # de traiter les travaux interrompus à la réouverture.

    def __init__(self, root=None, vector_path=None, *, recover=True, server_url=None):
        #parler de objet self
        #
        self.root = Path(root or data_root()).resolve()
        self.vector_path = Path(vector_path or qdrant_path(self.root)).resolve()
        self.server_url = server_url
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.closed = False
        try:
            self.client = (QdrantClient(url=server_url, timeout=10) if server_url
                           else QdrantClient(path=str(self.vector_path)))
        except RuntimeError as ex:
            raise StorageError('Stockage déjà ouvert par un autre processus. Fermez l’autre '
                               'application MaintiDoc ; ne supprimez pas le verrou Qdrant.') from ex
        try:
            self.manifest_path = self.root / 'documents.json'
            self.manifest = self._read_manifest()
            self.recovery_warnings = []
            if not recover:
                return
            self.recovery_warnings = self.cleanup_inactive()
            for job in (self.root / 'jobs').glob('*.json'):
                try:
                    state = json.loads(job.read_text(encoding='utf-8'))
                    if state.get('status') == 'indexing':
                        active = {d['generation'] for d in self.manifest['documents'].values()}
                        state['status'] = 'ready' if state.get('generation') in active else 'interrupted'
                        atomic_json(job, state)
                        if state['status'] == 'interrupted':
                            self.recovery_warnings.append('Indexation interrompue détectée : '
                                + state.get('name', job.stem) + '. Réimportez ce PDF pour reprendre.')
                except (OSError, ValueError) as ex:
                    self.recovery_warnings.append(f'Journal illisible {job.name} : {ex}')
        except Exception:
            self.client.close()
            raise

    @contextmanager
    def snapshot(self):
        """Hold the same lock during search, evidence loading and UI generation."""
        with self.lock:
            yield self

    def close(self):
        with self.lock:
            if not self.closed:
                self.client.close()
                self.closed = True

    def _read_manifest(self):
        if not self.manifest_path.exists():
            # Never interpret an existing vector store without its manifest as empty.
            if any(self.client.collection_exists(n) and self.client.count(n).count
                   for n in COLLECTIONS.values()):
                raise StorageError('Métadonnées documents.json absentes mais vecteurs présents. '
                                   'Restaurez une sauvegarde complète avant de continuer.')
            return {'schema_version': SCHEMA_VERSION, 'documents': {}, 'collections': {}}
        try:
            data = json.loads(self.manifest_path.read_text(encoding='utf-8'))
            if data['schema_version'] != SCHEMA_VERSION:
                raise ValueError('version de schéma incompatible')
            if not isinstance(data['documents'], dict) or not isinstance(data['collections'], dict):
                raise ValueError('manifest invalide')
            return data
        except (ValueError, KeyError) as ex:
            raise StorageError(f'Métadonnées illisibles : {ex}. Restaurez une sauvegarde.') from ex

    def _commit(self, manifest):
        if self.manifest_path.exists():
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
            atomic_json(self.root / 'manifest_history' / f'{stamp}.json', self.manifest)
        atomic_json(self.manifest_path, manifest)
        self.manifest = manifest

    def _committed_documents(self, document_id=None):
        seen = set()
        catalogs = [self.manifest]
        for path in sorted((self.root / 'manifest_history').glob('*.json'), reverse=True):
            try:
                catalog = json.loads(path.read_bytes())
                if isinstance(catalog.get('documents'), dict):
                    catalogs.append(catalog)
            except (OSError, ValueError, AttributeError):
                continue
        for catalog in catalogs:
            for key, document in catalog['documents'].items():
                if document_id is not None and key != document_id:
                    continue
                generation = document.get('generation') if isinstance(document, dict) else None
                if generation and generation not in seen:
                    seen.add(generation)
                    yield document

    def documents(self):
        with self.lock:
            return deepcopy(list(self.manifest['documents'].values()))

    def resolve(self, reference):
        path = (self.root / reference).resolve()
        if not path.is_relative_to(self.root):
            raise StorageError('Référence de fichier hors du stockage documentaire.')
        return path

    def load(self, document_id):
        with self.lock:
            doc = self.manifest['documents'][document_id]
            records = json.loads(self.resolve(doc['content_ref']).read_text(encoding='utf-8'))
            texts, tables, images = [], [], []
            for record in records:
                r = dict(record)
                r['document'] = doc['name']
                r['document_id'] = document_id
                if r['type'] == 'image':
                    r['bytes'] = self.resolve(r['content_ref']).read_bytes()
                    images.append(r)
                elif r['type'] == 'tableau':
                    tables.append(r)
                else:
                    texts.append(r)
            return texts, tables, images

    # Vérification des collections et publication des points documentaires.
    # Les points sont préparés par génération avant d’être rendus accessibles.

    def _collection(self, kind, dimension, model, configuration, staged_configs):
        name = COLLECTIONS[kind]
        expected = {'dimension': dimension, 'model': model, 'config': configuration,
                    'distance': 'Cosine'}
        # Later batches may see points inserted by this transaction before publication.
        old = self.manifest['collections'].get(name) or staged_configs.get(name)
        if old and old != expected:
            raise StorageError(f'Collection {name} incompatible (modèle/configuration/dimension). '
                               'Sauvegardez le stockage et reconstruisez dans un nouveau dossier ; '
                               'aucune collection existante ne sera supprimée.')
        if self.client.collection_exists(name):
            vectors = self.client.get_collection(name).config.params.vectors
            if (not isinstance(vectors, models.VectorParams) or vectors.size != dimension
                    or vectors.distance != models.Distance.COSINE):
                raise StorageError(f'Collection {name} : dimension ou distance incompatible.')
            if old is None and self.client.count(name).count:
                raise StorageError(f'Collection {name} sans configuration connue : restauration requise.')
        else:
            self.client.create_collection(name, vectors_config=models.VectorParams(
                size=dimension, distance=models.Distance.COSINE))
        return name, expected

    def _points(self, name, generation, *, with_vectors=False):
        result, offset = [], None
        while True:
            batch, offset = self.client.scroll(name, scroll_filter=self._filter([generation]),
                                                offset=offset, limit=128, with_vectors=with_vectors)
            result.extend(batch)
            if offset is None:
                return result

    def _verify(self, doc, *, staged=False):
        errors = []
        folder = self.resolve(doc['content_ref'])
        try:
            records = json.loads(folder.read_text(encoding='utf-8'))
            pdf = self.resolve(doc['source_pdf']).read_bytes()
            if hashlib.sha256(pdf).hexdigest() != doc['sha256']:
                errors.append('empreinte du PDF incorrecte')
            for record in records:
                if record['type'] == 'image':
                    path = self.resolve(record['content_ref'])
                    if hashlib.sha256(path.read_bytes()).hexdigest() != record['content_sha256']:
                        errors.append(f"Image modifiée : {record['id']}")
                else:
                    content = json.loads(self.resolve(record['content_ref']).read_text(encoding='utf-8'))
                    if any(content.get(k) != record.get(k) for k in ('id', 'page', 'type', 'text')):
                        errors.append(f"Contenu extrait incohérent : {record['id']}")
            provenance = verify_manifest(doc, records, self.resolve)
            originals = {proof_id: read_vector(folder.parent, entry)
                         for proof_id, entry in (provenance or {}).items()
                         if 'file_sha256' in entry['vector']}
            expected = {r['id']: r for r in records}
            for kind, count in doc['counts'].items():
                name = COLLECTIONS[kind]
                exists = self.client.collection_exists(name)
                vectors = None
                if exists and (count or provenance is not None):
                    vectors = self.client.get_collection(name).config.params.vectors
                    spec = self.manifest['collections'].get(name)
                    # Staged generations have not committed collection specs yet.
                    if spec and (not isinstance(vectors, models.VectorParams)
                                 or vectors.size != spec['dimension']
                                 or vectors.distance != models.Distance.COSINE):
                        errors.append(f'{name}: configuration physique incompatible')
                points = self._points(name, doc['generation'], with_vectors=staged) if exists else []
                if len(points) != count:
                    errors.append(f'{name}: {len(points)} vecteurs présents, {count} attendus')
                actual_ids = [p.payload.get('element_id') for p in points]
                expected_ids = {r['id'] for r in records if (r['type'] == 'image') == (kind == 'images')}
                if set(actual_ids) != expected_ids or len(actual_ids) != len(set(actual_ids)):
                    errors.append(f'{name}: identifiants de preuves manquants ou dupliqués')
                for point in points:
                    p = point.payload
                    record = expected.get(p.get('element_id'))
                    if provenance is not None and record:
                        entry = provenance[record['id']]
                        if (str(point.id) != entry['point_id']
                                or not isinstance(vectors, models.VectorParams)
                                or entry['vector']['dimension'] != vectors.size
                                or p.get('encoder_input_sha256') != entry['input']['sha256']
                                or p.get('provenance_entry_sha256') != entry_digest(entry)):
                            errors.append(f'Provenance du point incohérente : {point.id}')
                        if staged and record['id'] in originals:
                            original = originals[record['id']]
                            unit = original.astype(np.float64) / entry['vector']['l2_norm']
                            if (not isinstance(point.vector, list) or len(point.vector) != len(unit)
                                    or not np.allclose(point.vector, unit, atol=1e-6, rtol=1e-5)):
                                errors.append(f'Valeurs du point incohérentes : {point.id}')
                    if (not record or p.get('page') != record['page']
                            or p.get('type') != record['type']
                            or p.get('sha256') != doc['sha256']
                            or p.get('document_id') != doc['document_id']
                            or p.get('content_ref') != record['content_ref']
                            or p.get('source_pdf') != doc['source_pdf']
                            or p.get('embedding_model') != doc['config']['text_model' if kind == 'text' else 'image_model']
                            or p.get('schema_version') != SCHEMA_VERSION):
                        errors.append(f'Preuve incohérente : {point.id}')
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, EOFError) as ex:
            errors.append(str(ex))
        return errors

    def verify(self, document_id):
        with self.lock:
            return self._verify(self.manifest['documents'][document_id])

    def index(self, pdf, filename, extractor, text_encoder, image_encoder, *,
              force=False, replace_id=None, config=None, batch_size=16,
              text_profile=None, image_profile=None):
        """Encoders are lazy callables: existing compatible documents load no model."""
        config = deepcopy(config or INDEX_CONFIG)
        digest = hashlib.sha256(pdf).hexdigest()
        document_id = 'doc-' + digest
        with self.lock:
            docs = self.manifest['documents']
            for name, spec in self.manifest['collections'].items():
                if name in COLLECTIONS.values() and spec['config'] != config_id(config):
                    raise StorageError(f'Configuration de {name} modifiée. Sauvegardez et reconstruisez '
                                       'dans un nouveau MAINTIDOC_DATA_DIR. Anciennes données conservées.')
            if replace_id and replace_id not in docs:
                raise StorageError('Le document à remplacer n’existe plus.')
            current = docs.get(document_id)
            if current and current['config'] == config and not force:
                errors = self._verify(current)
                if errors:
                    raise StorageError('Index incomplet : ' + '; '.join(errors) + '. Réindexez ce document.')
                if replace_id and replace_id != document_id:
                    self.delete(replace_id)
                return deepcopy(current), True
            if not self.manifest_path.exists():
                atomic_json(self.manifest_path, self.manifest)
            revision = (current['revision'] + 1) if current else 1
            fingerprint = config_id(config)
            parent = self.root / 'documents' / document_id
            folder = parent / f'{fingerprint[:16]}-{revision}'
            while folder.exists():
                revision += 1
                folder = parent / f'{fingerprint[:16]}-{revision}'
            generation = f'{document_id}:{fingerprint}:{revision}'
            folder.mkdir(parents=True)
            (folder / 'source.pdf').write_bytes(pdf)
            journal = self.root / 'jobs' / (document_id + '.json')
            atomic_json(journal, {'status': 'indexing', 'generation': generation, 'name': filename})
            try:
                texts, tables, images = extractor(pdf, filename)
                records = []
                for item in [*texts, *tables, *images]:
                    r = {k: v for k, v in item.items() if k != 'bytes'}
                    if r['type'] == 'image':
                        image_path = folder / (r['id'] + '.png')
                        image_path.write_bytes(item['bytes'])
                        r['content_ref'] = image_path.relative_to(self.root).as_posix()
                        r['content_sha256'] = hashlib.sha256(item['bytes']).hexdigest()
                    else:
                        content_path = folder / (r['id'] + '.json')
                        atomic_json(content_path, r)
                        r['content_ref'] = content_path.relative_to(self.root).as_posix()
                    records.append(r)
                if not texts and not tables:
                    raise StorageError('PDF sans texte exploitable. Aucun OCR disponible : utilisez un PDF textuel.')
                atomic_json(folder / 'records.json', records)
                metadata = {'document_id': document_id, 'sha256': digest, 'name': Path(filename).name,
                            'generation': generation, 'revision': revision, 'config': config,
                            'source_pdf': (folder / 'source.pdf').relative_to(self.root).as_posix(),
                            'content_ref': (folder / 'records.json').relative_to(self.root).as_posix(),
                            'counts': {}, 'indexed_at': datetime.now(timezone.utc).isoformat(),
                            'status': 'ready'}
                snapshot = extraction_snapshot(metadata, records, self.resolve)
                extraction_path = folder / 'extraction.json'
                atomic_json(extraction_path, snapshot)
                provenance = {'schema_version': 2, 'document_id': document_id,
                              'generation': generation, 'extraction': snapshot,
                              'extraction_ref': extraction_path.relative_to(self.root).as_posix(),
                              'embeddings': {}}
                collection_configs = {}
                candidates = candidate_entries(self._committed_documents(document_id), digest, self.resolve) \
                    if text_profile or image_profile else {}
                for kind, elements, encoder, model, describe in (
                    ('text', [r for r in records if r['type'] != 'image'], text_encoder, config['text_model'], text_profile),
                    ('images', [r for r in records if r['type'] == 'image'], image_encoder, config['image_model'], image_profile)):
                    metadata['counts'][kind] = 0
                    profile = describe() if describe and elements and candidates else None
                    for start in range(0, len(elements), batch_size):
                        batch = elements[start:start + batch_size]
                        values = ([r['text'] for r in batch] if kind == 'text' else
                                  [read_rgb(self.resolve(r['content_ref'])) for r in batch])
                        inputs = [encoder_input(value) for value in values]
                        vectors, encoding = self._embedding_batch(
                            batch, values, inputs, candidates, model, profile, encoder)
                        name, spec = self._collection(kind, len(vectors[0]), model, fingerprint,
                                                      collection_configs)
                        collection_configs[name] = spec
                        points = []
                        for r, vector, input_ref, encoded in zip(batch, vectors, inputs, encoding):
                            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, generation + ':' + r['id']))
                            entry = {
                                'point_id': pid, 'input': input_ref, 'model': model,
                                'revision': encoded.revision, 'preprocessing': encoded.preprocessing,
                                'normalize': encoded.normalize,
                                'vector': {'dimension': vector.size, 'dtype': 'float32',
                                           'l2_norm': float(np.linalg.norm(vector.astype(np.float64))),
                                           'sha256_float32_le': sha256_digest(vector.astype('<f4').tobytes()),
                                           'file_sha256': save_vector(folder, pid, vector)},
                            }
                            provenance['embeddings'][r['id']] = entry
                            payload = {key: metadata[key] for key in ('document_id', 'sha256', 'source_pdf', 'generation')}
                            payload.update(page=r['page'], type=r['type'], element_id=r['id'],
                                           content_ref=r['content_ref'], embedding_model=model,
                                           schema_version=SCHEMA_VERSION, config_id=config_id(config),
                                           managed_by='maintidoc-step1',
                                           encoder_input_sha256=input_ref['sha256'],
                                           provenance_entry_sha256=entry_digest(entry))
                            points.append(models.PointStruct(id=pid, vector=vector.tolist(), payload=payload))
                        self.client.upsert(name, points=points, wait=True)
                        metadata['counts'][kind] += len(points)
                provenance_path = folder / 'provenance.json'
                atomic_json(provenance_path, provenance)
                metadata['provenance_ref'] = provenance_path.relative_to(self.root).as_posix()
                metadata['provenance_sha256'] = sha256_digest(provenance_path.read_bytes())
                errors = self._verify(metadata, staged=True)
                if errors:
                    raise StorageError('Validation de l’index : ' + '; '.join(errors))
                manifest = deepcopy(self.manifest)
                manifest['documents'][document_id] = metadata
                if replace_id and replace_id != document_id:
                    del manifest['documents'][replace_id]
                manifest['collections'].update(collection_configs)
                self._commit(manifest)
            except Exception as ex:
                atomic_json(journal, {'status': 'failed', 'generation': generation, 'error': str(ex)})
                self.cleanup_inactive()
                raise
            # Post-commit housekeeping must not make a successful activation look failed.
            self.recovery_warnings = self.cleanup_inactive()
            try:
                atomic_json(journal, {'status': 'ready', 'generation': generation})
            except OSError as ex:
                self.recovery_warnings.append(f'Index actif, journal non actualisé : {ex}')
            return deepcopy(metadata), False

    @staticmethod
    def _embedding_batch(batch, values, inputs, candidates, model, profile, encoder):
        vectors = [compatible_vector(candidates, record, input_ref, model, profile)
                   for record, input_ref in zip(batch, inputs)]
        missing = [i for i, vector in enumerate(vectors) if vector is None]
        encoding = [profile] * len(batch)
        if missing:
            encoded = encoder([values[i] for i in missing])
            if not isinstance(encoded, EncodedBatch):
                encoded = EncodedBatch(encoded, UNKNOWN, {'configuration': UNKNOWN}, UNKNOWN)
            computed = np.asarray(encoded.vectors, dtype=np.float32)
            if (computed.ndim != 2 or len(computed) != len(missing) or not computed.shape[1]
                    or not np.isfinite(computed).all()
                    or (np.linalg.norm(computed.astype(np.float64), axis=1) == 0).any()):
                raise StorageError('Embeddings invalides : matrice vide, non finie ou de mauvaise taille.')
            if len(missing) != len(batch) and (
                computed.shape[1], encoded.revision, encoded.preprocessing, encoded.normalize
            ) != (profile.dimension, profile.revision, profile.preprocessing, profile.normalize):
                raise StorageError('La configuration de l’encodeur a changé pendant le calcul du lot.')
            for i, vector in zip(missing, computed):
                vectors[i] = vector
                encoding[i] = encoded
        return vectors, encoding

    def delete(self, document_id):
        with self.lock:
            manifest = deepcopy(self.manifest)
            del manifest['documents'][document_id]
            # After commit, old vectors are immediately excluded even if cleanup fails.
            self._commit(manifest)
            self.recovery_warnings = self.cleanup_inactive()

    def cleanup_inactive(self):
        """Recover interrupted upserts; never drop collections or delete source files."""
        warnings = []
        committed = {d['generation'] for d in self._committed_documents()}
        for name in COLLECTIONS.values():
            if not self.client.collection_exists(name):
                continue
            try:
                offset, stale = None, []
                while True:
                    points, offset = self.client.scroll(name, offset=offset, limit=128, with_vectors=False)
                    stale.extend(p.id for p in points if p.payload.get('managed_by') == 'maintidoc-step1'
                                 and p.payload.get('generation') not in committed)
                    if offset is None:
                        break
                for start in range(0, len(stale), 128):
                    self.client.delete(name, points_selector=models.PointIdsList(points=stale[start:start+128]), wait=True)
            except Exception as ex:
                warnings.append(f'Nettoyage différé {name} : {ex}')
        return warnings


atexit.register(close_stores)
