"""Campagne MCP en STDIO sur deux copies de diagnostic. Exécution explicite uniquement."""

import argparse
from contextlib import closing, contextmanager, nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch
from urllib.request import urlopen
from uuid import uuid4

import anyio
from mcp import MCPError
from mcp.client import stdio

from core import mcp_agent, mcp_client, mcp_prompts, mcp_resources, mcp_tools
from tests.test_mcp import MANUAL, copy_diagnostic_snapshot


IMAGE = "qdrant/qdrant:v1.20.0"
CASES = ("A01", "X01", "B01", "V01", "O01", "M01", "T01", "N02")
PROMPTS = {
    "question_maintenance": {"question": "Quel seuil ?", "equipement": "SAN-FC 3000"},
    "procedure_technique": {"operation": "Vérification", "equipement": "SAN-FC 3000"},
    "analyse_tableau": {"reference": "P04-TAB01", "question": "Quelle valeur ?"},
    "analyse_schema": {"reference": "P04-IMG01", "question": "Quel libellé ?"},
    "verification_sources": {"affirmations": "Vérifier le seuil de capacité."},
}
REQUESTS = {
    "search_text": {"question": "EV-12 capacité seuil de charge"},
    "search_images": {"question": "orange warning diagram label"},
    "search_tables": {"question": "EV-12 capacité"},
    "search_hybrid": {"question": "EV-12 capacité seuil de charge"},
    "extract_ocr": {"image_ids": ["P04-IMG01"]},
    "get_evidence": {"evidence_ids": ["P06-TEXT"]},
}


def docker(*args):
    return subprocess.run(["docker", *args], check=True, text=True, capture_output=True,
                          timeout=90).stdout.strip()


@contextmanager
def isolated_qdrant():
    # Le conteneur de diagnostic est neuf et ses données résident en RAM.
    docker("image", "inspect", IMAGE, "--format", "{{.Id}}")
    identifier = docker("run", "-d", "--rm", "--pull", "never", "--name",
                        "maintidoc-mcp47-" + uuid4().hex[:12], "--tmpfs", "/qdrant/storage",
                        "-p", "127.0.0.1::6333", IMAGE)
    try:
        binding = docker("port", identifier, "6333/tcp")
        host, port = binding.rsplit(":", 1)
        assert host == "127.0.0.1" and int(port) != 6333
        url = "http://" + binding
        for _ in range(30):
            try:
                with urlopen(url + "/readyz", timeout=2):
                    break
            except OSError:
                sleep(1)
        else:
            raise RuntimeError("Le Qdrant temporaire ne répond pas.")
        with urlopen(url, timeout=5) as response:
            version = json.load(response)["version"]
        yield int(port), version
    finally:
        docker("stop", "--timeout", "10", identifier)


def emit(stream, **values):
    stream.write(json.dumps(values, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def compact(data):
    return {key: data.get(key) for key in ("status", "reason", "error", "warnings", "tools", "citations")} | {
        "published": bool(data.get("answer")),
        "proofs": [[proof["id"], proof["page"]] for proof in data.get("evidence", [])],
    }


def public_items(data):
    return {key: [{field: item.get(field) for field in
                  ("id", "page", "rank", "score", "rrf", "rerank_score", "source_sha256", "type",
                   "excerpt", "table_headers", "table_cells", "ocr_language", "ocr_status")}
                  for item in items]
            for key, items in {"items": data["items"], **data["channels"]}.items()}


async def trial(root, scope, port, generation_timeout, questions, out):
    backend = "server" if port is not None else "local"
    timings = {}
    spawn = stdio._create_platform_compatible_process

    async def observe(**kwargs):
        result = await spawn(**kwargs)
        timings["process_spawn_sec"] = perf_counter() - start
        return result

    start = perf_counter()
    options = dict(snapshot=root, document=scope["document_id"], generation=scope["generation_id"],
                   agentic=True, generation_timeout=generation_timeout, qdrant_port=port)
    with patch.object(stdio, "_create_platform_compatible_process", observe):
        async with mcp_client.create_client(**options) as client:
            timings["initialize_after_spawn_sec"] = perf_counter() - start - timings["process_spawn_sec"]
            emit(out, backend=backend, kind="initialize", **timings)
            assert {tool.name for tool in (await client.list_tools()).tools} == set(REQUESTS) | {mcp_agent.NAME}
            assert len((await client.list_resources()).resources) == 1
            assert len((await client.list_resource_templates()).resource_templates) == 6
            assert {prompt.name for prompt in (await client.list_prompts()).prompts} == set(PROMPTS)
            results = {}
            async def call(name, args):
                before = perf_counter()
                response = await client.call_tool(name, {"request": scope | args}, read_timeout_seconds=190)
                data = response.structured_content
                assert not response.is_error and data is not None, (name, response.content)
                return data, perf_counter() - before

            for name, args in REQUESTS.items():
                data, elapsed = await call(name, args)
                assert data["items"] and not data["warnings"], (name, data["warnings"])
                assert all(item["document_id"] == scope["document_id"]
                           and item["generation_id"] == scope["generation_id"] for item in data["items"])
                results[name] = public_items(data)
                emit(out, backend=backend, kind="tool", name=name, sec=elapsed,
                     request=scope | args, items=results[name])
            for name in ("search_text", "search_images", "search_hybrid"):
                data, elapsed = await call(name, REQUESTS[name])
                emit(out, backend=backend, kind="warm_tool", name=name, sec=elapsed,
                     count=len(data["items"]))
            model_scope = mcp_tools.Scope(**scope)
            for suffix in ("catalog", "metadata", "pages/4", "passages/P06-TEXT", "tables/P04-TAB01",
                           "images/P04-IMG01", "evidence/P06-TEXT"):
                uri = mcp_resources.CATALOG if suffix == "catalog" else mcp_resources.uri_for(model_scope, suffix)
                before = perf_counter()
                content = (await client.read_resource(uri)).contents[0]
                results[suffix] = content.text
                emit(out, backend=backend, kind="resource", name=suffix, sec=perf_counter()-before,
                     mime=content.mime_type, utf8_bytes=len(content.text.encode("utf-8")))
            for name, args in PROMPTS.items():
                messages = (await client.get_prompt(name, args)).messages
                assert json.loads(messages[1].content.text) == args
                results[name] = [m.content.text for m in messages]
                emit(out, backend=backend, kind="prompt", name=name, status="ok")
            for case in CASES:
                args = {"question": questions[case]["question"], "max_iterations": 1, "num_predict": 128}
                data, elapsed = await call(mcp_agent.NAME, args)
                results[case] = compact(data)
                emit(out, backend=backend, kind="agent", case=case, request=scope | args,
                     expected=questions[case].get("evidence", []), sec=elapsed, **results[case])
            for name, changed, code in (
                ("get_evidence", {"document_id": "outside", "evidence_ids": ["P06-TEXT"]}, "document_not_authorized"),
                ("get_evidence", {"generation_id": "old", "evidence_ids": ["P06-TEXT"]}, "stale_generation"),
                ("get_evidence", {"evidence_ids": ["foreign"]}, "evidence_not_found"),
                ("extract_ocr", {"image_ids": ["P06-TEXT"]}, "image_not_authorized"),
            ):
                failure = await client.call_tool(name, {"request": scope | changed})
                assert failure.is_error and code in failure.content[0].text
                emit(out, backend=backend, kind="scope", code=code)
            for uri in (mcp_resources.uri_for(model_scope, "evidence/%2Fetc"),
                        mcp_resources.uri_for(model_scope, "metadata").replace(MANUAL, "outside", 1)):
                try:
                    await client.read_resource(uri)
                except MCPError as error:
                    emit(out, backend=backend, kind="scope", code=error.message)
                else:
                    raise AssertionError("Ressource hors périmètre acceptée.")
            return results


async def probe_evidence(root, scope, port):
    async with mcp_client.create_client(snapshot=root, document=scope["document_id"],
                                        generation=scope["generation_id"], qdrant_port=port) as client:
        return await client.call_tool("get_evidence", {"request": scope | {"evidence_ids": ["P06-TEXT"]}})


async def concurrent_server_sessions(root, scope, port, out):
    catalog = json.loads((root / "documents.json").read_bytes())["documents"]
    first = catalog[MANUAL]
    first_records = json.loads((root / first["content_ref"]).read_bytes())
    other = next(doc for key, doc in catalog.items() if key != MANUAL and doc["counts"]["text"])
    source = mcp_client.PROJECT_ROOT / "data" / "step1"
    directory = Path(other["content_ref"]).parent
    shutil.copytree(source / directory, root / directory)
    other_records = json.loads((root / other["content_ref"]).read_bytes())
    foreign = next((r["id"] for r in first_records
                    if r["id"] not in {row["id"] for row in other_records}), None)
    results = {}

    async def read(label, selected, identifier, forbidden=None):
        approved = {"document_id": selected["document_id"], "generation_id": selected["generation"]}
        async with mcp_client.create_client(snapshot=root, document=approved["document_id"],
                                            generation=approved["generation_id"], qdrant_port=port) as client:
            result = await client.call_tool("get_evidence", {"request": approved | {"evidence_ids": [identifier]}})
            assert not result.is_error and result.structured_content["items"][0]["source_sha256"] == selected["sha256"]
            if forbidden is not None:
                rejection = await client.call_tool("get_evidence", {"request": approved | {"evidence_ids": [forbidden]}})
                assert rejection.is_error and "evidence_not_found" in rejection.content[0].text
            results[label] = approved

    async with anyio.create_task_group() as group:
        group.start_soon(read, "manual", first, "P06-TEXT")
        group.start_soon(read, "other", other, other_records[0]["id"], foreign)
    assert results["manual"] == scope and results["other"] != scope
    emit(out, backend="server", kind="concurrency", sessions=results, rejected_foreign_id=foreign)


async def security_checks(root, scope, port, out):
    backend = "local" if port is None else "server"
    unknown = await probe_evidence(root, scope | {"document_id": "unknown"}, port)
    assert unknown.is_error and "document_unknown" in unknown.content[0].text
    emit(out, backend=backend, kind="scope", code="document_unknown")
    options = dict(snapshot=root, document=scope["document_id"],
                   generation=scope["generation_id"], qdrant_port=port)
    async with mcp_client.create_client(**options) as first:
        result = await first.call_tool("extract_ocr", {"request": scope | {"image_ids": ["P04-IMG01"]}})
        assert not result.is_error and result.structured_content["items"][0]["excerpt"]
        empty = await first.call_tool("search_tables", {"request": scope | {"question": "zzvkjqzzq"}})
        assert not empty.is_error and not empty.structured_content["items"]
    # Le nouveau processus ne reçoit que la preuve d'image persistante, sans texte OCR.
    async with mcp_client.create_client(**options) as second:
        proof = await second.call_tool("get_evidence", {"request": scope | {"evidence_ids": ["P04-IMG01"]}})
        assert not proof.is_error and proof.structured_content["items"][0]["excerpt"] is None
    emit(out, backend=backend, kind="scope", code="ocr_ephemeral_and_empty_result")


def direct(root, scope, port, questions, out):
    from core.agent import build_agent_graph, create_tool_registry, initialize_state, invoke_agent
    from core.qdrant_storage import COLLECTIONS, DocumentStore

    backend = "server" if port is not None else "local"
    url = None if port is None else f"http://127.0.0.1:{port}"
    with closing(DocumentStore(root, root / "qdrant", recover=False, server_url=url)) as store:
        document = next(doc for doc in store.documents() if doc["document_id"] == MANUAL)
        records = {record["id"]: record for group in store.load(MANUAL) for record in group}
        registry = create_tool_registry(store)
        results = {}
        for kind, name in COLLECTIONS.items():
            spec = store.client.get_collection(name).config.params.vectors
            first, _ = store.client.scroll(name, scroll_filter=store._filter([document["generation"]]),
                                           limit=1, with_vectors=True)
            start = perf_counter()
            hits = store.search(kind, first[0].vector, [MANUAL], 5)
            assert all(hit["document_id"] == MANUAL for hit in hits)
            emit(out, backend=backend, kind="qdrant_query", name=name, size=spec.size,
                 distance=str(spec.distance), count=store.client.count(name, exact=True).count,
                 sec=perf_counter()-start, ids=[hit["id"] for hit in hits])
        for name, args in REQUESTS.items():
            request = mcp_tools.SPECS[name][0](**(scope | args))
            parameters = request.model_dump() | ({"candidate_limit": 10} if name == "search_hybrid" else {})
            start = perf_counter()
            raw = {} if name == "get_evidence" else registry[name].invoke(parameters)
            result = mcp_tools.project(name, request, document, records, raw).model_dump(mode="json")
            results[name] = public_items(result)
            emit(out, backend=backend, kind="direct_tool", name=name, sec=perf_counter()-start,
                 stages_ms=raw.get("timings", {}))
        graph = build_agent_graph(store, registry=registry, generation_options={"num_predict": 128})
        for case in CASES:
            start = perf_counter()
            state = invoke_agent(graph, initialize_state(questions[case]["question"], **scope, max_iterations=1))
            data = mcp_agent.project_result(scope, document, records, state, registry).model_dump(mode="json")
            results[case] = compact(data)
            emit(out, backend=backend, kind="direct_agent", case=case, sec=perf_counter()-start,
                 executed=state["executed_tools"], generate_ms=[
                     event["duration_ms"] for event in state["trace"] if event.get("event") == "generate"],
                 **results[case])
        return results


def compare_items(a, b):
    pairs = [(a[key], b[key]) for key in a]
    fields = {"score", "rrf", "rerank_score"}
    return {
        "same_ranked_ids": all([i["id"] for i in left] == [i["id"] for i in right] for left, right in pairs),
        "same_metadata": all(
            {i["id"]: {k: v for k, v in i.items() if k not in fields | {"rank"}} for i in left} ==
            {i["id"]: {k: v for k, v in i.items() if k not in fields | {"rank"}} for i in right}
            for left, right in pairs
        ),
        "score_max_delta": max((abs(i[k] - j[k])
                                for left, right in pairs for i in left for j in right if i["id"] == j["id"]
                                for k in fields if i[k] is not None and j[k] is not None), default=0.0),
    }


async def campaign(options, out):
    from qdrant_client import QdrantClient
    from core.qdrant_storage import DocumentStore
    from migrate_qdrant import copy_collections

    questions = {row["id"]: row for row in json.loads(
        Path("artifacts/agent/evaluation/questions_reference.json").read_bytes())["questions"]}
    with TemporaryDirectory(prefix="maintidoc-mcp47-") as tmp:
        root = Path(tmp)
        scope = copy_diagnostic_snapshot(root)
        target = nullcontext((None, None)) if options.local_only else isolated_qdrant()
        with target as (port, version):
            if port is not None:
                empty = await probe_evidence(root, scope, port)
                assert empty.is_error and "qdrant_collection_missing" in empty.content[0].text
                emit(out, backend="server", kind="failure", code="qdrant_collection_missing")
                with (closing(DocumentStore(root, root / "qdrant", recover=False)) as source,
                      closing(QdrantClient(url=f"http://127.0.0.1:{port}", timeout=30)) as server):
                    assert not server.get_collections().collections
                    copy_collections(source.client, server)
                emit(out, backend="server", kind="copied", version=version)
            if options.security_only:
                await security_checks(root, scope, None, out)
                if port:
                    await security_checks(root, scope, port, out)
                return
            local_results = await trial(root, scope, None, options.generation_timeout, questions, out)
            remote_results = await trial(root, scope, port, options.generation_timeout, questions, out) if port else None
            if port:
                await concurrent_server_sessions(root, scope, port, out)
            for label, selected, result in (("local", None, local_results), ("server", port, remote_results)):
                if result is None:
                    continue
                reference = direct(root, scope, selected, questions, out)
                for name in REQUESTS:
                    emit(out, backend=label, kind="parity_tool", name=name,
                         **compare_items(result[name], reference[name]))
                for case in CASES:
                    emit(out, backend=label, kind="parity_agent", case=case,
                         same_status=result[case]["status"] == reference[case]["status"],
                         same_proofs=result[case]["proofs"] == reference[case]["proofs"],
                         same_citations=result[case]["citations"] == reference[case]["citations"])
            if remote_results is not None:
                for name in REQUESTS:
                    emit(out, backend="both", kind="parity_tool", name=name,
                         **compare_items(local_results[name], remote_results[name]))
                for name in (set(local_results) - set(REQUESTS) - set(CASES)):
                    emit(out, backend="both", kind="parity_read", name=name,
                         equal=local_results[name] == remote_results[name])
                for case in CASES:
                    emit(out, backend="both", kind="parity_agent", case=case,
                         same_status=local_results[case]["status"] == remote_results[case]["status"],
                         same_proofs=local_results[case]["proofs"] == remote_results[case]["proofs"],
                         same_citations=local_results[case]["citations"] == remote_results[case]["citations"])
        if port is not None:
            failure = await probe_evidence(root, scope, port)
            assert failure.is_error and "qdrant_unavailable" in failure.content[0].text
            emit(out, backend="server", kind="failure", code="qdrant_unavailable_after_stop")
        reopened = await probe_evidence(root, scope, None)
        assert not reopened.is_error
        emit(out, backend="local", kind="reopen", status="ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--security-only", action="store_true", help="Vérifier les sessions et preuves OCR.")
    parser.add_argument("--generation-timeout", type=int, default=15, choices=range(5, 181), metavar="5..180")
    options = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      MAINTIDOC_RERANK_DOWNLOAD="0", OLLAMA_HOST="http://127.0.0.1:11434",
                      MAINTIDOC_OLLAMA_TIMEOUT=str(options.generation_timeout))
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as stream:
        anyio.run(campaign, options, stream)


if __name__ == "__main__":
    sys.exit(main())
