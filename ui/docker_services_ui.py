"""Run live service checks from the Streamlit process."""
from contextlib import ExitStack
import json
from pathlib import Path
import os
import socket
from threading import Lock
from time import perf_counter
import uuid

import streamlit as st
from ui.auth_ui import require_permission
from managed_storage import get_local_storage
from ollama import Client
from qdrant_client import QdrantClient

from core.storage.snapshot import open_diagnostic_snapshot
from storage_config import DEFAULT_PDF, data_root, ollama_host, ollama_model, qdrant_path, qdrant_server_url
from vector_store import COLLECTIONS, DocumentStore, atomic_json


_marker_lock = Lock()


def service_health():
    require_permission('documents:read')
    results = []

    def probe(label, operation):
        start = perf_counter()
        try:
            available = operation()
        except Exception:
            available = False
        results.append({'Service': label, 'État': 'Disponible' if available else 'Indisponible',
                        'Temps (ms)': round((perf_counter() - start) * 1000, 1)})

    def mcp():
        address = os.getenv('MAINTIDOC_MCP_SOCKET')
        if not address:
            return False
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(2)
            connection.connect(address)
        return True

    probe('Qdrant', lambda: get_local_storage().client.get_collections() is not None)
    probe('Ollama', lambda: Client(host=ollama_host(), timeout=3).list() is not None)
    probe('MCP · socket', mcp)
    if not os.getenv('MAINTIDOC_MCP_SOCKET'):
        results[-1]['État'] = 'Socket non configuré'
    return results


def run_service_checks():
    results = []
    root = data_root()

    def check(label, operation):
        start = perf_counter()
        try:
            message = operation()
            status = 'Réussite'
        except Exception as error:
            status = 'Échec'
            message = type(error).__name__
        results.append({'Vérification': label, 'Statut': status,
                        'Temps (ms)': round((perf_counter() - start) * 1000, 2),
                        'Message': message})

    with ExitStack() as resources:
        server_url = None
        client = None
        store = None

        def connection():
            nonlocal client, store, server_url
            server_url = qdrant_server_url()
            if server_url:
                client = QdrantClient(url=server_url, timeout=5)
                resources.callback(client.close)
            else:
                if not (qdrant_path(root) / 'meta.json').is_file():
                    raise FileNotFoundError(f'Index Qdrant local absent dans {qdrant_path(root)}')
                store = resources.enter_context(open_diagnostic_snapshot())
                client = store.client
            client.get_collections()
            return 'Qdrant serveur accessible' if server_url else 'Qdrant local accessible'

        def collections():
            if client is None:
                raise RuntimeError('Connexion Qdrant indisponible.')
            names = {item.name for item in client.get_collections().collections}
            details = [f'{name} ({client.count(name, exact=True).count} points)'
                       for name in COLLECTIONS.values() if name in names]
            missing = set(COLLECTIONS.values()) - names
            if missing:
                raise RuntimeError('Collections absentes · ' + ', '.join(sorted(missing))
                                   + '. Collections présentes · ' + (', '.join(details) or 'aucune'))
            return ', '.join(details)

        def tags():
            return [item.model for item in Client(host=ollama_host(), timeout=5).list().models]

        def ollama():
            return f'{len(tags())} modèle(s) disponible(s)'

        def model():
            name = ollama_model()
            if name not in tags():
                raise RuntimeError(f'{name} est absent de {ollama_host()}')
            return f'{name} est disponible.'

        def sources():
            manifest_file = root / 'documents.json'
            manifest = json.loads(manifest_file.read_bytes()) if manifest_file.is_file() else {}
            paths = [DEFAULT_PDF]
            for doc in manifest.get('documents', {}).values():
                source = (root / doc['source_pdf']).resolve()
                if not source.is_relative_to(root):
                    raise ValueError(f'Référence hors du stockage · {source}')
                paths.append(source)
            for path in paths:
                with path.open('rb') as source:
                    if b'%PDF-' not in source.read(1024):
                        raise ValueError(f'En-tête PDF absent · {path}')
            return f'{len(paths)} PDF lisible(s), dont {DEFAULT_PDF.name}.'

        def persistence():
            root.mkdir(parents=True, exist_ok=True)
            marker = root / '.docker-persistence-check.json'
            with _marker_lock:
                if marker.exists():
                    action = 'retrouvé et relu'
                else:
                    atomic_json(marker, {'id': str(uuid.uuid4())})
                    action = 'créé et relu'
                token = uuid.UUID(json.loads(marker.read_bytes())['id'])
            return f'Témoin {action} · {token}. Comparer cet identifiant après redémarrage.'

        def mcp():
            import asyncio
            from core.mcp_client import inspect_server

            report = asyncio.run(inspect_server(timeout=8))
            return f"{len(report['tools'])} outil(s) · protocole {report['protocol_version']}"

        def search():
            nonlocal store
            try:
                if client is None or not (root / 'documents.json').is_file():
                    raise RuntimeError('Connexion Qdrant ou catalogue indisponible.')
                if store is None:
                    store = DocumentStore(root, recover=False, server_url=server_url)
                    resources.callback(store.close)
                with store.snapshot():
                    for doc in store.documents():
                        for kind, name in COLLECTIONS.items():
                            if not doc['counts'].get(kind):
                                continue
                            points, _ = client.scroll(name, limit=1, with_vectors=True,
                                                      scroll_filter=store._filter([doc['generation']]))
                            if not points or points[0].vector is None:
                                raise RuntimeError(f'Vecteur actif introuvable dans {name}.')
                            hits = store.search(kind, points[0].vector, [doc['document_id']], 1,
                                                config=doc['config'])
                            if not hits:
                                raise RuntimeError(f'Aucun résultat de recherche dans {name}.')
                            hit = hits[0]
                            return f"{name} · {hit['id']} · page {hit['page']} · score {hit['score']:.4f}"
                raise RuntimeError('Aucun document indexé avec des vecteurs actifs.')
            finally:
                resources.close()

        check('Connexion Qdrant', connection)
        check('Collections Qdrant', collections)
        check('Connexion Ollama', ollama)
        check('Disponibilité du générateur LLM', model)
        if os.getenv('MAINTIDOC_MCP_SOCKET'):
            check('Découverte MCP authentifiée', mcp)
        check('Accès aux fichiers sources', sources)
        check('Stockage persistant', persistence)
        check('Recherche vectorielle de test', search)

    return results


def render_docker_services():
    require_permission('diagnostics:run')
    st.title('Monitoring')
    st.caption('Conteneur Docker' if Path('/.dockerenv').exists() else 'Processus local')
    st.caption(f'Générateur · {ollama_model()}')
    st.caption('LangSmith · ' + ('activé' if os.getenv('LANGSMITH_TRACING', '').lower() == 'true' else 'désactivé'))
    status_path = Path('/proc/self/status')
    if status_path.is_file():
        for line in status_path.read_text().splitlines():
            if line.startswith('VmRSS:'):
                st.metric('Mémoire résidente de Streamlit', f'{int(line.split()[1]) / 1024:.1f} Mio')
                break
    if st.button('Lancer les diagnostics', type='primary'):
        require_permission('diagnostics:run')
        with st.spinner('Vérification des services…'):
            st.session_state['docker_service_checks'] = run_service_checks()
            st.session_state['workspace_health'] = service_health()
    if 'docker_service_checks' in st.session_state:
        st.dataframe(st.session_state['docker_service_checks'], hide_index=True)
        st.dataframe(st.session_state['workspace_health'], hide_index=True)
