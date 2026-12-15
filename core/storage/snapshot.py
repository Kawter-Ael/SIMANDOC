"""Diagnostics de lecture sur le stockage ouvert par l'application."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from core.storage.config import data_root, qdrant_path, qdrant_server_url
from core.storage.qdrant import COLLECTIONS, DocumentStore


@contextmanager
def open_diagnostic_snapshot(*, local_root=None):
    """Open a temporary Qdrant snapshot without starting recovery on the live data."""
    root = Path(local_root) if local_root is not None else data_root()
    catalog_path = root / 'documents.json'
    server_url = None if local_root is not None else qdrant_server_url()
    if server_url:
        original = catalog_path.read_bytes() if catalog_path.is_file() else None
        store = DocumentStore(root, recover=False, server_url=server_url)
        try:
            yield store
            current = catalog_path.read_bytes() if catalog_path.is_file() else None
            if current != original:
                raise RuntimeError('Le catalogue a changé pendant le test. Relancez le test.')
        finally:
            store.close()
        return

    source = root / 'qdrant' if local_root is not None else qdrant_path(root)
    metadata_path = source / 'meta.json'
    catalog = catalog_path.read_bytes()
    metadata = metadata_path.read_bytes()
    with TemporaryDirectory(prefix='maintidoc-diagnostic-') as directory:
        copy = Path(directory)
        (copy / 'meta.json').write_bytes(metadata)
        for name in COLLECTIONS.values():
            relative = Path('collection') / name / 'storage.sqlite'
            if not (source / relative).is_file():
                continue
            (copy / relative).parent.mkdir(parents=True)
            with closing(sqlite3.connect((source / relative).as_uri() + '?mode=ro', uri=True)) as database:
                with closing(sqlite3.connect(copy / relative)) as backup:
                    database.backup(backup, pages=-1)
        store = DocumentStore(root, copy, recover=False)
        try:
            if store.manifest != json.loads(catalog):
                raise RuntimeError('Le catalogue a changé pendant la copie. Relancez le test.')
            yield store
            if catalog_path.read_bytes() != catalog or metadata_path.read_bytes() != metadata:
                raise RuntimeError('Le catalogue a changé pendant le test. Relancez le test.')
        finally:
            store.close()
