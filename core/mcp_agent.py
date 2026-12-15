"""Adaptateur MCP pour l'état final du graphe Agentic RAG."""

from functools import partial
import logging
import re
from time import monotonic
from typing import Literal

import anyio
from mcp import MCPError
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from core.mcp_tools import Identifier, Question, Scope


NAME = "run_agentic_rag"
DEADLINE_MARGIN = 15
NODES = frozenset(("analyze", "plan", "retrieve", "evaluate", "rewrite", "clarify",
                   "context", "generate", "validate", "finalize"))
SAFE_REASONS = frozenset(("answered", "needs_clarification", "insufficient_evidence", "out_of_domain",
                          "contradictory_evidence", "invalid_response", "correction_limit",
                          "repeated_search", "no_new_search", "search_limit"))
LOG = logging.getLogger(__name__)
PRIVATE_TEXT = re.compile(r"(?i)(?:\b[a-z]:[\\/]|\\\\[^\s]+[\\/]|file://|\b(?:sk|hf)[_-][A-Za-z0-9_-]{16,})")


class AgentRequest(Scope):
    question: Question
    max_iterations: int = Field(default=3, ge=1, le=3)
    num_predict: int = Field(default=512, ge=32, le=512)


class Citation(BaseModel):
    id: Identifier
    page: int = Field(ge=1)


class Evidence(Citation):
    type: Literal["texte", "tableau", "image"]
    excerpt: str | None = None
    source_sha256: str
    extraction: Literal["ocr"] | None = None


class AgentResult(Scope):
    status: Literal["published", "clarification", "abstention", "technical_error"]
    answer: str | None = None
    clarification: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    reason: str | None = None
    nodes: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)


def _result(scope, status, **fields):
    return AgentResult(**scope, status=status, **fields)


def project_result(scope, document, records, state, tool_names):
    final = state["final_result"]
    if not final or any(final.get(key) != value or state.get(key) != value for key, value in scope.items()):
        return _result(scope, "technical_error", error="invalid_graph_scope")
    status = final["status"]
    if status != state["status"] or status in {"pending", "technical_error", "generation_changed"}:
        code = "stale_generation" if status == "generation_changed" else "graph_failed"
        return _result(scope, "technical_error", error=code)

    # Aucun brouillon, résultat brut d'outil ou exception interne ne traverse MCP.
    evidence = {}
    for proof in state["context"] or state["evidence"]:
        record = records.get(proof["id"])
        if (not record or any(proof.get(key) != value for key, value in scope.items())
                or proof.get("generation") != scope["generation_id"]
                or proof.get("source_sha256") != document["sha256"]
                or any(proof.get(key) != record.get(key) for key in ("page", "type"))):
            return _result(scope, "technical_error", error="invalid_evidence_scope")
        content = proof.get("content")
        if content is not None and PRIVATE_TEXT.search(content):
            content = None
        evidence[(record["id"], record["page"])] = Evidence(
            id=record["id"], page=record["page"], type=record["type"], excerpt=content,
            source_sha256=document["sha256"], extraction="ocr" if proof.get("extraction") == "ocr" else None,
        )
    fields = {
        "evidence": list(evidence.values())[:6],
        "nodes": [event["event"] for event in state["trace"] if event.get("event") in NODES][:32],
        "tools": [name for name in state["executed_tools"] if name in tool_names][:96],
        "warnings": ["route_c_warning"] if state["errors"] else [],
        "reason": final["stop_reason"] if final["stop_reason"] in SAFE_REASONS else None,
    }
    if status == "needs_clarification":
        question = final["clarification_question"]
        if not question or PRIVATE_TEXT.search(question):
            return _result(scope, "technical_error", error="invalid_clarification")
        return _result(scope, "clarification", clarification=question, **fields)
    if status in {"insufficient_evidence", "out_of_domain"}:
        return _result(scope, "abstention", **fields)
    if status != "answered":
        return _result(scope, "technical_error", error="invalid_graph_status")
    answer, citations = final["answer"], final["citations"]
    if (state["validation_status"] != "valid" or final["validation_status"] != "valid"
            or not answer or answer != state["answer"] or PRIVATE_TEXT.search(answer)
            or not citations or any((item["id"], item["page"]) not in evidence for item in citations)):
        return _result(scope, "technical_error", error="publication_blocked")
    return _result(scope, "published", answer=answer, citations=citations, **fields)


def _execute(tools, request, search_timeout, generation_timeout):
    from httpx import TimeoutException

    scope = request.model_dump(include={"document_id", "generation_id"})
    if not tools.busy.acquire(blocking=False):
        return _result(scope, "technical_error", error="server_busy")
    try:
        root, document = tools._active(request)
        records = tools._check_snapshot(root, document)
        from core.agent import create_tool_registry, initialize_state, invoke_agent
        from core.agents.models import generation_backend
        from core.agents.orchestrator import build_multi_agent_graph

        remaining = search_timeout
        expiration = None

        def verify():
            """Contrôler la politique et la génération avant la lecture ou la publication."""
            if tools._active(request)[1] != document:
                raise ToolError("stale_generation")

        def budget(function, generation):
            def invoke(**arguments):
                """Revérifier le document et appliquer le budget avant l’outil."""
                nonlocal remaining, expiration
                if remaining <= 0:
                    expiration = "search_deadline_exceeded"
                    raise TimeoutError
                verify()
                start = monotonic()
                try:
                    return function(**arguments)
                except Exception as exc:
                    cause = exc
                    while cause is not None:
                        if generation and isinstance(cause, (TimeoutException, TimeoutError)):
                            expiration = "generation_deadline_exceeded"
                            break
                        cause = cause.__cause__
                    raise
                finally:
                    if not generation:
                        remaining -= monotonic() - start
                        if remaining <= 0:
                            expiration = "search_deadline_exceeded"
            return invoke

        with tools._open_store(root, document) as store:
            # Les wrappers bornent les appels sans changer le registre ni les nœuds de l’agent.
            registry = {name: tool.model_copy(update={"func": budget(tool.func, name == "generate_answer")})
                        for name, tool in create_tool_registry(store, generate=generation_backend(document, verify)).items()}
            graph = build_multi_agent_graph(store, registry=registry, verify=verify,
                                            timeout=search_timeout + 2 * generation_timeout,
                                      generation_options={"num_predict": request.num_predict})
            initial = initialize_state(request.question, **scope, max_iterations=request.max_iterations)
            state = invoke_agent(graph, initial)
            verify()
        if expiration:
            return _result(scope, "technical_error", error=expiration)
        result = project_result(scope, document, {record["id"]: record for record in records}, state, registry)
        verify()
        return result
    except ToolError as exc:
        allowed = {"document_not_configured", "document_not_authorized", "stale_generation",
                   "document_unknown", "invalid_snapshot", "qdrant_unavailable", "qdrant_collection_missing"}
        return _result(scope, "technical_error", error=str(exc) if str(exc) in allowed else "graph_failed")
    except Exception:
        LOG.exception("Échec d'exécution de l’agent")
        return _result(scope, "technical_error", error="graph_failed")
    finally:
        tools.busy.release()


async def validate_agent_call(ctx, call_next):
    if (ctx.method == "tools/call" and isinstance(ctx.params, dict) and ctx.params.get("name") == NAME):
        args = ctx.params.get("arguments")
        try:
            if not isinstance(args, dict) or args.keys() != {"request"}:
                raise ValueError
            AgentRequest.model_validate(args["request"])
        except (ValidationError, ValueError):
            raise MCPError(-32602, "invalid_arguments") from None
    return await call_next(ctx)


def register_agent_tool(server, tools, search_timeout, generation_timeout):
    @server.tool(name=NAME, description="Exécuter le graphe Agentic RAG avec contrôle de publication.",
                 annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    async def run_agentic_rag(request: AgentRequest) -> AgentResult:
        # Un calcul natif en cours peut continuer. Le verrou reste détenu par le worker.
        with anyio.move_on_after(search_timeout + 2 * generation_timeout + DEADLINE_MARGIN):
            return await anyio.to_thread.run_sync(partial(_execute, tools, request, search_timeout, generation_timeout),
                                                  abandon_on_cancel=True)
        return _result(request.model_dump(include={"document_id", "generation_id"}),
                       "technical_error", error="deadline_exceeded")
