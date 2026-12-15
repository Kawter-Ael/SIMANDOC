"""Configuration des générateurs, sans modifier les variables globales du processus."""
import json
import os
from pathlib import Path
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProviderSettings:
    groq_key: str = field(repr=False)
    groq_model: str = ''
    allow_public: bool = False
    base_model: str = ''

    @property
    def groq_ready(self):
        return bool(self.groq_key and self.groq_model and self.allow_public)


def provider_settings():
    # Ce fichier optionnel permet de configurer le conteneur existant sans le recréer.
    # Il ne contient que les quatre paramètres autorisés, pas le .env complet.
    path = Path.home() / '.maintidoc-providers.json'
    values = {}
    if path.exists():
        try:
            values = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(values, dict):
                raise ValueError
        except (OSError, ValueError):
            # Une configuration illisible ne doit pas activer un envoi distant.
            return ProviderSettings('')
    def get(key):
        value = values.get(key, os.getenv(key, ''))
        return value.strip() if isinstance(value, str) else ''
    return ProviderSettings(get('GROQ_API_KEY'), get('MAINTIDOC_GROQ_MODEL'),
                            get('MAINTIDOC_GROQ_ALLOW_PUBLIC').lower() == 'true',
                            get('MAINTIDOC_OLLAMA_BASE_MODEL'))


def model_name(choice):
    if choice == 'local':
        from storage_config import ollama_model
        return ollama_model()
    settings = provider_settings()
    if choice == 'base' and settings.base_model:
        return settings.base_model
    if choice == 'groq' and settings.groq_ready:
        return settings.groq_model
    raise ValueError('Modèle non configuré ou non autorisé.')


def cloud_client(*, num_predict=512, reasoning_effort=None):
    settings = provider_settings()
    if not settings.groq_ready:
        raise PermissionError('Groq non configuré ou non autorisé.')
    from langchain_groq import ChatGroq
    options = {'reasoning_effort': reasoning_effort} if reasoning_effort else {}
    return ChatGroq(model=settings.groq_model, api_key=settings.groq_key,
                    temperature=0, max_tokens=num_predict, timeout=45, max_retries=0, **options)
