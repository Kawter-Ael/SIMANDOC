"""Services historiques de stockage et validation des réponses."""
from __future__ import annotations

from core.qdrant_storage import (
    COLLECTIONS,
    SafeStorageError,
    StorageError,
    atomic_json,
    collection_summary,
    get_local_storage,
    get_store,
    inspect_points,
)
from core.rag import validate_citations
from httpx import TimeoutException, ConnectError
from qdrant_client import models


def safe_error(error: Exception) -> str:
    if isinstance(error, SafeStorageError):
        return str(error)
    if isinstance(error, TimeoutException):
        return 'Ollama a dépassé le délai de réponse. Sur CPU, réduisez le contexte ou le nombre d’images puis réessayez.'
    if isinstance(error, (ConnectError, ConnectionError)):
        return 'Le service Ollama local est inaccessible. Vérifiez qu’il est démarré sur cet ordinateur.'
    if isinstance(error, FileNotFoundError):
        return 'Un fichier source manque. Réimportez le PDF original pour réparer ses références.'
    if isinstance(error, PermissionError):
        return 'Accès aux fichiers refusé. Vérifiez les permissions et les applications utilisant ce dossier.'
    if isinstance(error, StorageError):
        return 'Stockage local indisponible ou incohérent. Vérifiez son verrou, sa configuration et ses références.'
    if isinstance(error, OSError):
        return 'Lecture ou écriture locale impossible. Vérifiez les fichiers, les permissions et l’espace disque.'
    return 'Opération impossible. Vérifiez le PDF, les modèles installés et le service Ollama local.'


def validate_response(response: object) -> dict:
    """Validate the model's JSON envelope without coercing types."""
    if not isinstance(response, dict):
        raise SafeStorageError('La réponse doit être un objet JSON.')
    if response.get('status') not in ('answered', 'needs_clarification'):
        raise SafeStorageError('Le statut de la réponse est invalide.')
    if not isinstance(response.get('answer'), str):
        raise SafeStorageError('Le texte de réponse est invalide.')
    if not isinstance(response.get('citations'), list):
        raise SafeStorageError('Les citations doivent être une liste.')
    uncertainties = response.get('uncertainties')
    if not isinstance(uncertainties, list) or any(not isinstance(v, str) for v in uncertainties):
        raise SafeStorageError('Les incertitudes doivent être une liste de textes.')
    return response
