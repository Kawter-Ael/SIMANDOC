"""Contrats publics et accès documentaire borné des outils MCP."""

from contextlib import contextmanager
from functools import partial

import json
import logging
from pathlib import Path
import re
from tempfile import gettempdir
from threading import Lock
from typing import Annotated, Literal
from urllib.parse import quote

import anyio
from langsmith import tracing_context
from mcp import MCPError
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, StringConstraints, ValidationError


from core.governance import GovernanceError, check_document_access, get_authorized_documents


Identifier = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"^[\w:.-]+$")]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
MAX_RESPONSE = 192_000
MAX_EXCERPT = 3600
LOG = logging.getLogger(__name__)


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    document_id: Identifier
    generation_id: Identifier


class Search(Scope):
    question: Question
    top_k: int = Field(default=5, ge=1, le=10)


class Hybrid(Search):
    visual_query: Question | None = None
    use_rerank: bool = True


class OCR(Scope):
    image_ids: list[Identifier] = Field(min_length=1, max_length=2)
    language: Literal["fra", "eng", "fra+eng", "eng+fra"] = "fra+eng"


class Evidence(Scope):
    evidence_ids: list[Identifier] = Field(min_length=1, max_length=10)


class Item(Scope):
    id: Identifier
    page: int
    type: Literal["texte", "tableau", "image"]
    source_sha256: str
    content_sha256: str | None = None
    bbox: JsonValue = None
    notebook_element_id: str | None = None
    rank: int | None = None
    score: FiniteFloat | None = None
    dense_score: FiniteFloat | None = None
    rerank_score: FiniteFloat | None = None
    rrf: FiniteFloat | None = None
    rrf_rank: int | None = None
    sources: list[str] | None = None
    excerpt: str | None = None
    table_headers: list[JsonValue] | None = None
    table_cells: list[JsonValue] | None = None
    extraction: str | None = None
    ocr_language: str | None = None
    ocr_status: Literal["extracted", "empty"] | None = None
    uri: str | None = None


class Result(Scope):
    items: list[Item]
    channels: dict[str, list[Item]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


# Une liste explicite relie les six contrats aux seuls outils autorisés.
SPECS = {
    "search_text": (Search, 120, "Rechercher les passages indexés avec BGE-M3."),
    "search_images": (Search, 120, "Rechercher les images indexées à partir de texte avec CLIP."),
    "search_tables": (Search, 15, "Rechercher les lignes des tableaux et leurs valeurs d’origine."),
    "search_hybrid": (Hybrid, 180, "Combiner les recherches hybrides et leurs scores, sans OCR."),
    "extract_ocr": (OCR, 40, "Lire au plus deux images indexées avec Tesseract."),
    "get_evidence": (Evidence, 15, "Consulter les preuves du document actif par identifiant."),
}


async def validate_call(ctx, call_next):
    # Contrôler les arguments JSON d’origine avant toute conversion par le SDK.
    if ctx.method == "tools/call" and isinstance(ctx.params, dict):
        name = ctx.params.get("name")
        if isinstance(name, str) and name in SPECS:
            arguments = ctx.params.get("arguments")
            try:
                if not isinstance(arguments, dict) or set(arguments) != {"request"}:
                    raise ValueError
                SPECS[name][0].model_validate(arguments["request"])
            except (ValidationError, ValueError):
                raise MCPError(-32602, "invalid_arguments") from None
    return await call_next(ctx)


def _local_file(root, reference):
    relative = Path(reference)
    if relative.anchor or ".." in relative.parts or ":" in reference:
        raise ToolError("invalid_snapshot")
    location = root.joinpath(relative)
    resolved = location.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ToolError("invalid_snapshot")
    return resolved


class DocumentTools:
    def __init__(self, root: Path | None, scope: Scope | None, qdrant_port: int | None = None, *,
                 catalog_url: str | None = None, principal=None):
        self.principal = principal
        if qdrant_port is not None and (type(qdrant_port) is not int or not 1024 <= qdrant_port <= 65535
                                        or qdrant_port == 6333):
            raise ValueError("Utiliser un port loopback de diagnostic distinct du port Qdrant par défaut.")
        self.root = root
        self.scope = scope
        self.catalog_url = catalog_url
        self.server_url = (f"http://127.0.0.1:{qdrant_port}" if qdrant_port is not None else catalog_url)
        self.busy = Lock()

    def _active(self, request):
        if self.root is None or (self.scope is None and self.catalog_url is None):
            raise ToolError("document_not_configured")
        if self.scope is not None and request.document_id != self.scope.document_id:
            raise ToolError("document_not_authorized")
        root = self.root.resolve(strict=True)
        temp = Path(gettempdir()).resolve()
        if self.catalog_url is None and (root == temp or not root.is_relative_to(temp)):
            raise ToolError("invalid_snapshot")
        document = self.active_documents(root).get(request.document_id)
        if document is None:
            if self.principal is not None:
                raise ToolError("document_not_authorized")
            raise ToolError("document_unknown")
        if document["document_id"] != request.document_id:
            raise ToolError("invalid_snapshot")
        if self.principal is not None:
            try:
                document = check_document_access(self.principal(), document)
            except GovernanceError:
                raise ToolError("document_not_authorized") from None
        if (document["generation"] != request.generation_id
                or (self.scope is not None and request.generation_id != self.scope.generation_id)):
            raise ToolError("stale_generation")
        return root, document

    def visible_documents(self, root):
        """Ne publier que les documents autorisés par la politique courante."""
        documents = self.active_documents(root)
        if self.principal is None:
            return documents
        return {doc["document_id"]: doc
                for doc in get_authorized_documents(self.principal(), documents.values())}

    def active_documents(self, root):
        if self.catalog_url is not None and not (root / "documents.json").exists():
            return {}
        manifest = _local_file(root, "documents.json")
        return json.loads(manifest.read_bytes())["documents"]

    @staticmethod
    def _document_records(root, document, max_bytes=None):
        # Vérifier les chemins avant que DocumentStore.load lise les octets des images.
        document_id, fingerprint, revision = document["generation"].rsplit(":", 2)
        if (document_id != document["document_id"] or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
                or str(document["revision"]) != revision):
            raise ToolError("invalid_snapshot")
        # Le dossier est dérivé de la génération autorisée, comme lors de l'indexation.
        generation = root / "documents" / document_id / f"{fingerprint[:16]}-{revision}"
        records_file = _local_file(root, document["content_ref"])
        if generation.resolve() != generation or records_file != generation / "records.json":
            raise ToolError("invalid_snapshot")
        with records_file.open("rb") as source:
            data = source.read() if max_bytes is None else source.read(max_bytes + 1)
        if max_bytes is not None and len(data) > max_bytes:
            raise ToolError("resource_too_large")
        records = json.loads(data)
        for reference in [document["source_pdf"], *(record["content_ref"] for record in records)]:
            if not _local_file(root, reference).is_relative_to(generation):
                raise ToolError("invalid_snapshot")
        return records

    def _check_snapshot(self, root, document):
        from core.qdrant_storage import COLLECTIONS

        records = DocumentTools._document_records(root, document)
        if self.server_url is not None:
            return records
        # Qdrant Local ouvre des fichiers en écriture pour son verrou et SQLite.
        # La copie doit contenir de vrais fichiers, sans lien vers le magasin original.
        vector_dir = root / "qdrant"
        if vector_dir.resolve() != vector_dir or not (vector_dir / "meta.json").is_file():
            raise ToolError("qdrant_unavailable")
        for path in vector_dir.rglob("*"):
            if path.is_symlink() or path.is_junction() or path.resolve() != path:
                raise ToolError("invalid_snapshot")
            if path.is_file() and path.stat().st_nlink != 1:
                raise ToolError("invalid_snapshot")
        metadata = json.loads((vector_dir / "meta.json").read_bytes())
        if not set(metadata["collections"]) <= set(COLLECTIONS.values()):
            raise ToolError("invalid_snapshot")
        if any(document["counts"][kind] and name not in metadata["collections"]
               for kind, name in COLLECTIONS.items()):
            raise ToolError("qdrant_collection_missing")
        return records

    @contextmanager
    def _open_store(self, root, document):
        from core.qdrant_storage import COLLECTIONS, DocumentStore

        store = None
        try:
            try:
                store = DocumentStore(root, root / "qdrant", recover=False, server_url=self.server_url)
                if self.server_url is not None:
                    for kind, collection in COLLECTIONS.items():
                        if document["counts"][kind] and not store.client.collection_exists(collection):
                            raise ToolError("qdrant_collection_missing")
            except ToolError:
                raise
            except Exception:
                LOG.exception("Ouverture du stockage Qdrant de diagnostic impossible")
                raise ToolError("qdrant_unavailable") from None
            yield store
        finally:
            if store is not None:
                store.close()

    def _execute(self, name, request):
        if not self.busy.acquire(blocking=False):
            raise ToolError("server_busy")
        try:
            root, document = self._active(request)
            records = self._check_snapshot(root, document)
            by_id = {record["id"]: record for record in records}
            if name == "extract_ocr" and any(by_id.get(key, {}).get("type") != "image"
                                              for key in request.image_ids):
                raise ToolError("image_not_authorized")
            if name == "get_evidence" and set(request.evidence_ids) - by_id.keys():
                raise ToolError("evidence_not_found")
            from core.agent import create_tool_registry

            with self._open_store(root, document) as store:
                if name == "get_evidence":
                    by_id = {record["id"]: record for group in store.load(request.document_id)
                             for record in group}
                    raw = {}
                else:
                    arguments = request.model_dump()
                    # Réutiliser les outils du graphe.
                    if name == "search_hybrid":
                        arguments["candidate_limit"] = 10
                    try:
                        with tracing_context(enabled=False):
                            raw = create_tool_registry(store)[name].invoke(arguments)
                    except Exception:
                        self._active(request)
                        LOG.exception("Échec interne de %s", name)
                        message = {
                            "extract_ocr": "ocr_unavailable",
                            "search_text": "encoder_or_qdrant_unavailable",
                            "search_images": "encoder_or_qdrant_unavailable",
                        }.get(name, "document_tool_unavailable")
                        raise ToolError(message) from None
            result = project(name, request, document, by_id, raw)
            # Rejeter le résultat si le catalogue a changé pendant le calcul.
            _, current = self._active(request)
            if current != document:
                raise ToolError("stale_generation")
            if len(result.model_dump_json().encode("utf-8")) > MAX_RESPONSE:
                raise ToolError("result_too_large")
            return result
        except ToolError:
            raise
        except (ValidationError, TypeError):
            LOG.exception("Sortie documentaire non sérialisable")
            raise ToolError("invalid_result") from None
        except Exception:
            LOG.exception("Lecture documentaire impossible")
            raise ToolError("document_tool_unavailable") from None
        finally:
            self.busy.release()

    async def invoke(self, name, request):
        # Le calcul non interruptible garde le verrou jusqu’à sa vraie terminaison.
        with anyio.move_on_after(SPECS[name][1]):
            return await anyio.to_thread.run_sync(
                partial(self._execute, name, request), abandon_on_cancel=True
            )
        raise ToolError("deadline_exceeded")


def project(name, request, document, records, raw):
    from core.rag import best_passage, passages

    scope = request.model_dump(include={"document_id", "generation_id"})

    def item(hit, *, evidence=False):
        record = records[hit["id"]]
        expected = scope | {"generation": request.generation_id,
                            "page": record["page"], "type": record["type"],
                            "source_sha256": document["sha256"]}
        if any(key in hit and hit[key] != value for key, value in expected.items()):
            raise ToolError("invalid_provenance")
        fields = {key: hit[key] for key in ("rank", "score", "dense_score", "rerank_score",
                                           "rrf", "rrf_rank", "sources") if key in hit}
        excerpt = hit.get("extrait") or hit.get("content")
        if name == "extract_ocr":
            excerpt = hit["text"]
            fields.update(extraction="ocr", ocr_language=hit["ocr_language"],
                          ocr_status="extracted" if excerpt else "empty")
        elif evidence:
            excerpt = record.get("text") if record["type"] != "image" else None
            uri_parts = map(lambda value: quote(value, safe=""),
                            (request.document_id, request.generation_id, record["id"]))
            doc, generation, identifier = uri_parts
            fields["uri"] = f"maintidoc://documents/{doc}/generations/{generation}/evidence/{identifier}"
        elif not excerpt and record["type"] != "image":
            excerpt = best_passage(request.question, record)
        rows = record.get("rows")
        if record["type"] == "tableau" and rows and excerpt:
            # Retrouver la ligne originale via la représentation des passages.
            fields["table_headers"] = rows[0]
            for row, passage in zip((row for row in rows[1:] if isinstance(row, list)), passages(record)):
                if passage == excerpt:
                    fields["table_cells"] = row
                    break
        return Item(**scope, id=record["id"], page=record["page"], type=record["type"],
                    source_sha256=document["sha256"], content_sha256=record.get("content_sha256"),
                    bbox=record.get("bbox"), notebook_element_id=record.get("notebook_element_id"),
                    excerpt=excerpt[:MAX_EXCERPT] if excerpt is not None else None, **fields)

    if name == "get_evidence":
        return Result(**scope, items=[item({"id": key}, evidence=True)
                                      for key in dict.fromkeys(request.evidence_ids)])
    if any(raw.get(key) != value for key, value in scope.items()):
        raise ToolError("invalid_provenance")
    if name == "extract_ocr":
        return Result(**scope, items=[item(hit) for hit in raw["images"]])
    if name == "search_hybrid":
        channels = {key: [item(hit) for hit in raw[key][:request.top_k]]
                    for key in ("text_hits", "visual_hits", "lexical", "tables", "evidence")}
        # Les étapes connues restent visibles, sans le texte brut des exceptions.
        allowed = {"Encodage texte", "Encodage visuel", "Qdrant texte initial", "Qdrant visuel initial",
                   "Qdrant texte", "Qdrant visuel", "RRF initiale", "BM25",
                   "Recherche dans les tableaux", "RRF hybride", "Reranking", "Sélection"}
        warnings = [warning if warning in allowed else "Étape hybride indisponible"
                    for warning in raw["errors"]]
        return Result(**scope, items=[item(hit) for hit in raw["hits"][:request.top_k]],
                      channels=channels, warnings=warnings)
    return Result(**scope, items=[item(hit) for hit in raw["hits"][:request.top_k]])


def register_tools(server, tools):
    def handler(name, schema):
        async def call(request) -> Result:
            return await tools.invoke(name, request)

        call.__annotations__["request"] = schema
        return call

    for name, (schema, _, description) in SPECS.items():
        server.add_tool(handler(name, schema), name=name, description=description,
                        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
