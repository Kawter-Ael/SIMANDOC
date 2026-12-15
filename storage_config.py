"""Historical storage configuration import."""
import sys

from core.storage import config

sys.modules[__name__] = config
