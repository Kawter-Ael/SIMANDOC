"""Envoi optionnel de mesures operationnelles sans etat documentaire."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import logging
import os
from uuid import uuid4

from langsmith import Client
from langsmith.run_trees import RunTree

LOG = logging.getLogger(__name__)
LABELS = {
    "analyze": "Question Analysis", "plan": "Search Planning",
    "retrieve": "Document Search", "rewrite": "Query Reformulation",
    "clarify": "Clarification", "evaluate": "Evidence Evaluation",
    "context": "Context Building", "generate": "LLM Generation",
    "validate": "Source and Citation Validation",
}
AGENTS = {"retrieval_agent": "Retrieval Agent", "reasoning_agent": "Reasoning Agent",
          "validation_agent": "Validation Agent"}
KNOWN_TOOLS = frozenset({
    "search_text", "search_tables", "search_images", "search_hybrid", "extract_ocr",
    "rerank_evidence", "build_context", "generate_answer", "validate_answer",
})
DECISIONS = frozenset({"NEEDS_RETRIEVAL", "NEEDS_CLARIFICATION", "INSUFFICIENT_EVIDENCE",
                       "EVIDENCE_READY", "ANSWER_READY", "NEEDS_CORRECTION", "APPROVED", "ABSTENTION"})
STATUSES = frozenset({"answered", "pending", "needs_clarification", "insufficient_evidence",
                      "technical_error", "generation_changed", "out_of_domain"})


def operations(trace):
    """Projeter les seules mesures autorisees, sans identifiants ni texte libre."""
    for event in trace:
        name = event.get("event")
        owner = event.get("agent")
        if name not in LABELS or owner not in AGENTS:
            continue
        duration = event.get("duration_ms")
        decision = event.get("decision")
        tokens = event.get("tokens") or {}
        diagnostic = {key: event[key] for key in ('exception_type', 'http_status', 'provider_code') if key in event}
        diagnostic.update({key: tokens[key] for key in ('backend', 'model', 'text_evidence',
                           'visual_evidence', 'finish_reason', 'parsing') if key in tokens})
        yield {"agent": AGENTS[owner], "step": LABELS[name], **diagnostic,
               "tokens": {key: tokens[key] for key in ("input_tokens", "output_tokens")
                          if type(tokens.get(key)) is int and tokens[key] >= 0},
               "duration_ms": duration if type(duration) in {int, float} and 0 <= duration < 86400000 else 0,
               "decision": decision if decision in DECISIONS else None,
               "tools": [tool for tool in event.get("tools", ()) if tool in KNOWN_TOOLS]}


@lru_cache(maxsize=1)
def _client():
    """Construire le client a envoi differe avec le masquage SDK force."""
    return Client(hide_inputs=True, hide_outputs=True, auto_batch_tracing=True, timeout_ms=3000)


def publish(trace, status):
    """Envoyer des spans expurges; une panne du traceur reste sans effet sur le RAG."""
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true" or not os.getenv("LANGSMITH_API_KEY"):
        return
    try:
        grouped = defaultdict(list)
        for row in operations(trace):
            grouped[row["agent"]].append(row)
        if not grouped:
            return
        end = datetime.now(timezone.utc)
        root = RunTree(id=uuid4(), name="MaintiDoc Multi-Agent", run_type="chain", inputs={},
                       start_time=end - timedelta(milliseconds=sum(
                           row["duration_ms"] for rows in grouped.values() for row in rows)),
                       project_name=os.getenv("LANGSMITH_PROJECT", "MaintiDoc_SAN"),
                       tags=["MaintiDoc", "Multi-Agent", "RAG"], client=_client(),
                       extra={"metadata": {"architecture": "multi-agent",
                                           "status": status if status in STATUSES else "unknown"}})
        root.end(outputs={}, end_time=end)
        root.post()
        for name, rows in grouped.items():
            child = root.create_child(name, run_type="chain", inputs={}, start_time=root.start_time)
            child.end(outputs={}, end_time=end)
            child.post()
            for row in rows:
                step = child.create_child(row["step"], run_type="chain", inputs={},
                                          start_time=end - timedelta(milliseconds=row["duration_ms"]),
                                          extra={"metadata": {key: row[key] for key in
                                                              ("duration_ms", "decision", "tools", "tokens")}})
                step.end(outputs={}, end_time=end)
                step.post()
    except Exception as error:
        LOG.debug("Trace operationnelle indisponible (%s)", type(error).__name__)
