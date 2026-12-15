"""Anciens imports de l'extraction PDF et du pipeline RAG."""
import hashlib
import io
import json
import re

import numpy as np
from PIL import Image
import pymupdf

from core.document_processing import parse_pdf, sha256
from core.rag import (
    _citation_key,
    build_context,
    call_vlm,
    compact,
    fuse_rrf,
    validate_citations,
    verify_answer_passages,
)
