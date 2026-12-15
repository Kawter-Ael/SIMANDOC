"""Copy the embedded catalogue and its existing vectors to a dedicated Qdrant server."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from qdrant_client import QdrantClient, models

from core.storage.snapshot import open_diagnostic_snapshot
from vector_store import DocumentStore


def batches(client, name):
    offset = None
    while True:
        points, offset = client.scroll(name, offset=offset, limit=64, with_vectors=True)
        yield points
        if offset is None:
            break


def compare(actual, expected, name):
    if (actual.id != expected.id or actual.payload != expected.payload
            or not np.allclose(actual.vector, expected.vector, rtol=1e-5, atol=1e-6)):
        raise RuntimeError(f'{name}: point incompatible {actual.id}')


def copy_collections(source, target):
    names = {item.name for item in source.get_collections().collections}
    existing = {item.name for item in target.get_collections().collections}
    if existing - names:
        raise RuntimeError('Le serveur cible contient des collections étrangères au catalogue.')
    for name in sorted(names):
        vectors = source.get_collection(name).config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise RuntimeError(f'{name}: schéma vectoriel inattendu.')
        if name in existing:
            actual = target.get_collection(name).config.params.vectors
            if not isinstance(actual, models.VectorParams) or (actual.size, actual.distance) != (vectors.size, vectors.distance):
                raise RuntimeError(f'{name}: schéma déjà présent incompatible.')
            for batch in batches(target, name):
                originals = {p.id: p for p in source.retrieve(
                    name, ids=[p.id for p in batch], with_vectors=True)} if batch else {}
                for point in batch:
                    if point.id not in originals:
                        raise RuntimeError(f'{name}: point étranger {point.id}.')
                    compare(point, originals[point.id], name)

    for name in sorted(names):
        if name not in existing:
            target.create_collection(name, vectors_config=source.get_collection(name).config.params.vectors)
        for batch in batches(source, name):
            if not batch:
                continue
            target.upsert(name, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
                                        for p in batch], wait=True)
            copied = {p.id: p for p in target.retrieve(name, ids=[p.id for p in batch], with_vectors=True)}
            for original in batch:
                compare(copied[original.id], original, name)
        count = source.count(name, exact=True).count
        if target.count(name, exact=True).count != count:
            raise RuntimeError(f'{name}: nombre de points différent après transfert.')
        print(f'{name}: {count} points vérifiés.')


def migrate(source, destination, url):
    source, destination = source.resolve(), destination.resolve()
    if not (source / 'documents.json').is_file() or not (source / 'qdrant' / 'meta.json').is_file():
        raise ValueError('Catalogue local ou index Qdrant absent de la source.')
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError('Choisissez un dossier de destination neuf, hors du catalogue source.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.maintidoc-migration-', dir=destination.parent) as work:
        staging = Path(work) / 'catalogue'

        def skip_local_index(directory, names):
            return {'qdrant'} if Path(directory) == source else set()

        with open_diagnostic_snapshot(local_root=source) as embedded:
            shutil.copytree(source, staging, ignore=skip_local_index)
            if embedded.manifest != json.loads((staging / 'documents.json').read_bytes()):
                raise RuntimeError('Le catalogue a changé pendant la copie.')
            with closing(QdrantClient(url=url, timeout=30)) as target:
                copy_collections(embedded.client, target)
            server = DocumentStore(staging, recover=False, server_url=url)
            try:
                for doc in server.documents():
                    problems = server.verify(doc['document_id'])
                    if problems:
                        raise RuntimeError(f"{doc['name']}: " + ' / '.join(problems))
            finally:
                server.close()
        staging.rename(destination)
    print(f'Catalogue copié dans {destination}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/step1'))
    parser.add_argument('--destination', type=Path, default=Path('data/step1-docker'))
    parser.add_argument('--url', default='http://127.0.0.1:6333')
    args = parser.parse_args()
    migrate(args.source, args.destination, args.url)
