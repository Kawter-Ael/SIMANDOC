"""Ancien chemin d'import des fonctionnalités du stockage Qdrant."""
import sys

from core import qdrant_storage

# Partager les objets, le registre des clients et les cibles de mocks.
sys.modules[__name__] = qdrant_storage
