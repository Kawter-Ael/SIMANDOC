"""Ressources documentaires MCP en lecture seule sur une copie autorisée."""

from functools import partial
import json
import logging
from mimetypes import guess_type
import re
from threading import BoundedSemaphore
from urllib.parse import quote, unquote

import anyio
from mcp import MCPError
from mcp.server.mcpserver.exceptions import ToolError

from core.mcp_tools import Evidence, Scope, _local_file, project


CATALOG = "maintidoc://catalog/documents"
DOCUMENT = "maintidoc://documents/{doc}/generations/{gen}"
MAX_BYTES = 192_000
MAX_RECORD_BYTES = 8_000_000
DEADLINE = 15
NOT_FOUND = -32002
LOG = logging.getLogger(__name__)


def uri_for(scope, suffix):
    return DOCUMENT.format(doc=quote(scope.document_id, safe=""),
                           gen=quote(scope.generation_id, safe="")) + "/" + suffix


async def validate_resource_call(ctx, call_next):
    # Examiner l'URI avant que son analyse puisse normaliser une traversée.
    if ctx.method == "resources/read" and isinstance(ctx.params, dict):
        uri = ctx.params.get("uri")
        if not isinstance(uri, str) or len(uri) > 1200:
            raise MCPError(-32602, "invalid_uri")
        if uri != CATALOG:
            match = re.fullmatch(r"maintidoc://documents/([^/]+)/generations/([^/]+)/(.+)", uri)
            if not match:
                code = -32602 if re.search(r"[\\?#%]|(?:^|/)\.\.(?:/|$)", uri) else NOT_FOUND
                raise MCPError(code, "invalid_uri" if code == -32602 else "resource_not_found")
            doc, gen, suffix = match.groups()
            if (not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", doc)
                    or not re.fullmatch(r"(?:[A-Za-z0-9._:-]|%3[aA])+", gen)
                    or not 1 <= len(unquote(gen)) <= 256 or unquote(gen) in (".", "..")
                    or re.search(r"[\\%?#\x00-\x20]|(?:^|/)\.{1,2}(?:/|$)", suffix)):
                raise MCPError(-32602, "invalid_uri")
            if suffix != "metadata":
                kind, sep, element = suffix.partition("/")
                if kind not in {"pages", "passages", "tables", "images", "evidence"}:
                    raise MCPError(NOT_FOUND, "resource_not_found")
                pattern = r"[1-9][0-9]{0,8}" if kind == "pages" else r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,255}"
                if not sep or not re.fullmatch(pattern, element):
                    raise MCPError(-32602, "invalid_uri")
    return await call_next(ctx)


def _metadata(scope, document, records, page_count):
    return scope.model_dump() | {
        "name": document["name"],
        "source_sha256": document["sha256"],
        "page_count": page_count,
        "pages_with_elements": len({record["page"] for record in records}),
        "element_types": sorted({record["type"] for record in records}),
        "indexing": {key: document[key] for key in ("revision", "indexed_at", "status", "counts")
                     if key in document},
    }


def _element_reference(scope, document, record):
    return scope.model_dump() | {
        "id": record["id"], "page": record["page"], "type": record["type"],
        "source_sha256": document["sha256"],
        "content_sha256": record.get("content_sha256"),
        "extraction_origin": record.get("extraction_origin"),
    }


def _content(kind, scope, document, records, element, page_count):
    if kind in {"catalog", "metadata"}:
        data = _metadata(scope, document, records, page_count)
        return {"documents": [data]} if kind == "catalog" else data
    if kind == "pages":
        page = int(element)
        if page > page_count:
            raise MCPError(NOT_FOUND, "page_not_found")
        groups = {"texte": "passages", "tableau": "tables", "image": "images"}
        result = scope.model_dump() | {"page": page, "source_sha256": document["sha256"],
                                      "passages": [], "tables": [], "images": [], "evidence_ids": []}
        for record in records:
            if record["page"] == page:
                group = groups[record["type"]]
                key = quote(record["id"], safe="")
                result[group].append({"id": record["id"], "uri": uri_for(scope, f"{group}/{key}")})
                result["evidence_ids"].append(record["id"])
        return result
    expected_type = {"passages": "texte", "tables": "tableau", "images": "image"}.get(kind)
    record = next((item for item in records if item["id"] == element), None)
    if record is None or (expected_type is not None and record["type"] != expected_type):
        raise MCPError(NOT_FOUND, {"passages": "passage_not_found", "tables": "table_not_found",
                                   "images": "image_not_found", "evidence": "evidence_not_found"}[kind])
    base = _element_reference(scope, document, record)
    if kind == "passages":
        # L'en-tête donne la provenance. Le texte après la ligne vide est intact.
        return json.dumps(base, ensure_ascii=False, allow_nan=False) + "\n\n" + record["text"]
    if kind == "tables":
        rows = record.get("rows") or []
        return base | {"headers": rows[0] if rows else [], "rows": rows[1:], "text": record["text"]}
    if kind == "images":
        return base | {"content_type": guess_type(record["content_ref"])[0] or "application/octet-stream",
                       "width": record.get("width"), "height": record.get("height"),
                       "evidence_uri": uri_for(scope, "evidence/" + quote(element, safe=""))}
    request = Evidence(**scope.model_dump(), evidence_ids=[element])
    return project("get_evidence", request, document, {element: record}, {}).items[0].model_dump(
        mode="json", exclude_none=True
    )


def register_resources(server, tools):
    workers = BoundedSemaphore(2)

    def read(kind, scope, element=None):
        if not workers.acquire(blocking=False):
            raise MCPError(-32000, "server_busy")
        try:
            if scope is None:
                documents = []
                if tools.catalog_url is not None:
                    root = tools.root.resolve()
                    visible = tools.visible_documents(root)
                    for document_id, document in visible.items():
                        current = Scope(document_id=document_id, generation_id=document["generation"])
                        documents.append(current.model_dump() | {
                            "name": document["name"], "metadata_uri": uri_for(current, "metadata"),
                        })
                    if tools.visible_documents(root) != visible:
                        raise ToolError("stale_generation")
                content = json.dumps({"documents": documents}, ensure_ascii=False)
                if len(content.encode("utf-8")) > MAX_BYTES:
                    raise ToolError("resource_too_large")
                return content
            root, document = tools._active(scope)
            records = tools._document_records(root, document, max_bytes=MAX_RECORD_BYTES)
            page_count = None
            if kind in {"catalog", "metadata", "pages"}:
                import pymupdf

                with pymupdf.open(_local_file(root, document["source_pdf"])) as pdf:
                    page_count = pdf.page_count
            data = _content(kind, scope, document, records, element, page_count)
            content = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, allow_nan=False)
            if tools._active(scope)[1] != document:
                raise ToolError("stale_generation")
            if len(content.encode("utf-8")) > MAX_BYTES:
                raise ToolError("resource_too_large")
            return content
        except MCPError:
            raise
        except ToolError as exc:
            raise MCPError(NOT_FOUND, str(exc)) from None
        except Exception:
            LOG.exception("Échec de lecture d'une ressource documentaire")
            raise MCPError(-32603, "resource_read_failed") from None
        finally:
            workers.release()

    async def run(kind, scope, element=None):
        with anyio.move_on_after(DEADLINE):
            return await anyio.to_thread.run_sync(partial(read, kind, scope, element),
                                                  abandon_on_cancel=True)
        raise MCPError(-32000, "deadline_exceeded")

    @server.resource(CATALOG, mime_type="application/json", description="Catalogue autorisé pour la session.")
    async def catalog() -> str:
        return await run("catalog", tools.scope)

    @server.resource(DOCUMENT + "/metadata", mime_type="application/json", description="Métadonnées publiques.")
    async def metadata(doc: str, gen: str) -> str:
        return await run("metadata", Scope(document_id=doc, generation_id=gen))

    @server.resource(DOCUMENT + "/pages/{page}", mime_type="application/json", description="Références d'une page.")
    async def pages(doc: str, gen: str, page: str) -> str:
        return await run("pages", Scope(document_id=doc, generation_id=gen), page)

    def register(kind, description, mime_type="application/json"):
        async def resource(doc: str, gen: str, id: str) -> str:
            return await run(kind, Scope(document_id=doc, generation_id=gen), id)

        server.resource(DOCUMENT + f"/{kind}/{{id}}", name=kind, description=description,
                        mime_type=mime_type)(resource)

    register("passages", "Passage original et provenance.", "text/plain")
    register("tables", "En-têtes et cellules d'origine.")
    register("images", "Métadonnées de figure.")
    register("evidence", "Preuve documentaire persistante.")
