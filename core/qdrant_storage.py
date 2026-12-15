"""Historical Qdrant storage import."""
import sys

from core.storage import qdrant

sys.modules[__name__] = qdrant
