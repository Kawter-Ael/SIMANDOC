"""Historical encoder import."""
import sys

from core.retrieval import embeddings

sys.modules[__name__] = embeddings
