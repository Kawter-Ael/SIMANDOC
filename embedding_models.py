"""Ancien chemin d'import des modèles BGE-M3 et CLIP."""
import sys

from core import embedding_models

# Les deux imports partagent les mêmes modèles, caches et cibles de mocks.
sys.modules[__name__] = embedding_models
