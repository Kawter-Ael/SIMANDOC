"""Affichage des images dans la vue documentaire authentifiée."""

from base64 import b64encode
from html import escape
from io import BytesIO

from PIL import Image
import streamlit as st

from ui.auth_ui import require_permission


def render_document_image(data: bytes, caption: str, *, verify) -> None:
    """Afficher une image intégrée à la vue, sans URL média publique."""
    require_permission("documents:read")
    verify()
    with Image.open(BytesIO(data)) as image, BytesIO() as png:
        image.thumbnail((1300, 1300))
        image.convert("RGBA").save(png, format="PNG")
        encoded = b64encode(png.getvalue()).decode("ascii")
    verify()
    st.html(f'<img src="data:image/png;base64,{encoded}" alt="{escape(caption)}" '
            'style="max-width:100%;height:auto">')
    st.caption(caption)
