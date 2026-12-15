"""Page Streamlit de diagnostic MCP pour Lab1."""

from contextlib import closing, contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import quote
from urllib.request import urlopen

import anyio
from mcp import MCPError
import streamlit as st

from core import mcp_client
from core.mcp_resources import CATALOG
from core.mcp_tools import SPECS
from core.qdrant_storage import COLLECTIONS
from storage_config import data_root, ollama_host, qdrant_server_url
from ui.test_limits import global_test_timeout
from core.governance import get_authorized_documents
from core.governance.access import verify_document_policy
from core.security.audit import audit_event
from ui.auth_ui import current_user, require_permission


SOURCE = data_root() if mcp_client.compose_enabled() else mcp_client.PROJECT_ROOT / "data" / "step1"
AGENT = "run_agentic_rag"
STATE = "mcp_test_receipts"
TITLES = {"catalog": "Catalogue", "metadata": "Métadonnées", "pages": "Pages",
          "passages": "Passages", "tables": "Tableaux", "images": "Images", "evidence": "Preuves"}
SENSITIVE = re.compile(r"(?i)\b[A-Z]:[\\/][^\r\n\"']+|\\\\[^\s]+|\b(?:sk|hf)[_-][A-Za-z0-9_-]{16,}")


def _diagnostic_port():
    value = os.getenv("MAINTIDOC_MCP_DIAGNOSTIC_PORT", "")
    port = int(value) if value.isascii() and value.isdecimal() and len(value) <= 5 else None
    return port if port and 1024 <= port <= 65535 and port != 6333 else None


def _catalog():
    try:
        return json.loads((SOURCE / "documents.json").read_bytes())["documents"]
    except (OSError, ValueError, KeyError):
        return {}


def _visible_catalog():
    """Filtrer le catalogue du diagnostic avec le compte Streamlit courant."""
    return {doc["document_id"]: doc
            for doc in get_authorized_documents(current_user(), _catalog().values())}


def _document_directory(document):
    relative = Path(document["content_ref"]).parent
    source = (SOURCE / relative).resolve()
    if (relative.anchor or ".." in relative.parts or source != SOURCE.resolve() / relative
            or not source.is_relative_to(SOURCE.resolve() / "documents")):
        raise ValueError("La référence documentaire est hors périmètre.")
    return relative, source


@contextmanager
def _snapshot(document, port):
    # SQLite copie les index en lecture seule. Le serveur MCP ouvre uniquement la copie.
    with TemporaryDirectory(prefix="maintidoc-mcp-ui-") as directory:
        target = Path(directory)
        catalog = (SOURCE / "documents.json").read_bytes()
        current = json.loads(catalog)["documents"].get(document["document_id"])
        if current is None or any(document.get(key) != value for key, value in current.items()):
            raise ValueError("La génération sélectionnée a changé.")
        (target / "documents.json").write_bytes(catalog)
        relative, source = _document_directory(current)
        if any(path.is_symlink() or path.is_junction() for path in source.rglob("*")):
            raise ValueError("Un lien non autorisé est présent dans la génération.")
        shutil.copytree(source, target / relative)
        if port is None:
            vectors = SOURCE / "qdrant"
            metadata = (vectors / "meta.json").read_bytes()
            (target / "qdrant").mkdir()
            (target / "qdrant" / "meta.json").write_bytes(metadata)
            for name in COLLECTIONS.values():
                path = Path("collection") / name / "storage.sqlite"
                if not (vectors / path).is_file():
                    continue
                destination = target / "qdrant" / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                with (closing(sqlite3.connect((vectors / path).as_uri() + "?mode=ro", uri=True)) as original,
                      closing(sqlite3.connect(destination)) as copy):
                    original.backup(copy)
            if (vectors / "meta.json").read_bytes() != metadata:
                raise ValueError("L'index a changé pendant la copie.")
        if (SOURCE / "documents.json").read_bytes() != catalog:
            raise ValueError("Le catalogue a changé pendant la copie.")
        yield target


def _model(value):
    return value.model_dump(mode="json", by_alias=True, exclude_none=True)


async def _exchange(options, method, arguments, timeout):
    session = (mcp_client.create_compose_client() if mcp_client.compose_enabled()
               else mcp_client.create_client(**options))
    with anyio.fail_after(timeout):
        async with session as client:
            try:
                if method == "initialize":
                    return {"server": _model(client.server_info), "protocol": client.protocol_version,
                            "capabilities": _model(client.server_capabilities)}
                if method == "availability":
                    return _model(await client.list_tools())
                if method == "discover":
                    return {"tools": [_model(item) for item in (await client.list_tools()).tools],
                            "resources": [_model(item) for item in await mcp_client.collect_pages(
                                client.list_resources, "resources")],
                            "templates": [_model(item) for item in await mcp_client.collect_pages(
                                client.list_resource_templates, "resource_templates")],
                            "prompts": [_model(item) for item in await mcp_client.collect_pages(
                                client.list_prompts, "prompts")],
                            "capabilities": _model(client.server_capabilities)}
                if method == "tools/call":
                    return _model(await client.call_tool(**arguments))
                if method == "resources/read":
                    return _model(await client.read_resource(**arguments))
                return _model(await client.get_prompt(**arguments))
            except MCPError as error:
                # Garder le code protocolaire. L'exécution du bloc ferme le sous-processus.
                return {"protocol_error": error.code, "message": str(error)}


def perform(method, arguments, settings, scoped=False):
    require_permission("diagnostics:run")
    user = current_user()
    start = perf_counter()
    timeout = settings["session_timeout"]
    compose = settings.get("backend") == "Compose"
    document = settings["document"] if scoped else None
    if method == "tools/call" and arguments["name"] == AGENT:
        timeout = (570 if compose
                   else max(timeout, settings["search_timeout"] + 2 * settings["generation_timeout"] + 30))
    try:
        if scoped and document is None:
            raise ValueError("Sélectionnez un document autorisé.")
        visible = _visible_catalog() if method == "resources/read" and arguments.get("uri") == CATALOG else None
        if document is not None:
            verify_document_policy(user, document, document["governance"])
        if compose:
            data = anyio.run(_exchange, {}, method, arguments, timeout)
        elif scoped and settings["backend"] == "Server" and settings["port"] is None:
            raise ValueError("Le port de diagnostic Server doit être configuré au lancement.")
        elif document:
            port = settings["port"] if settings["backend"] == "Server" else None
            with _snapshot(document, port) as root:
                options = dict(snapshot=root, document=document["document_id"], generation=document["generation"],
                               qdrant_port=port, agentic=settings["agentic"],
                               search_timeout=settings["search_timeout"],
                               generation_timeout=settings["generation_timeout"])
                data = anyio.run(_exchange, options, method, arguments, timeout)
        else:
            data = anyio.run(_exchange, {}, method, arguments, timeout)
        require_permission("diagnostics:run")
        if document is not None and _visible_catalog().get(document["document_id"]) != document:
            raise ValueError("La politique ou la génération a changé. Le résultat est écarté.")
        if visible is not None and visible != _visible_catalog():
            raise ValueError("Le catalogue autorisé a changé. Le résultat est écarté.")
    except TimeoutError:
        data = {"timeout": True, "message": "Délai de session dépassé."}
    except ValueError as error:
        data = {"error": True, "message": str(error)}
    except Exception:
        data = {"error": True, "message": "La session MCP a échoué. Vérifiez le service et le périmètre de diagnostic."}
    if method == "tools/call" and arguments["name"] == AGENT:
        structured = data.get("structuredContent") or {}
        # L'interface conserve seulement la projection publique pour l'outil agentique.
        if structured.get("status") != "published":
            structured.pop("answer", None)
        data.pop("content", None)
    audit_event('mcp_call', 'error' if {'error', 'protocol_error', 'timeout'} & data.keys() or data.get('isError')
                else 'success', user=user, document_id=document['document_id'] if document else None)
    return {"method": method, "arguments": arguments, "result": data, "seconds": perf_counter() - start}


def _loose_status(receipt):
    data = receipt["result"]
    structured = data.get("structuredContent") or {}
    error = structured.get("error") or ""
    tool_error = data["content"][0].get("text", "") if data.get("isError") and data.get("content") else ""
    if data.get("timeout") or "deadline" in error or "deadline_exceeded" in tool_error:
        return "délai dépassé"
    if any(data.get(key) for key in ("error", "protocol_error", "isError")) or structured.get("status") == "technical_error":
        return "erreur"
    return "réussi"


def _show_receipt(receipt):
    status = _loose_status(receipt)
    st.caption(f"{receipt['method']} · {status} · {receipt['seconds']:.2f} s")
    data = receipt["result"]
    if status != "réussi":
        detail = data.get("message") or (data.get("structuredContent") or {}).get("error")
        if not detail and data.get("content"):
            detail = data["content"][0].get("text")
        st.error(SENSITIVE.sub("[masqué]", detail or "Le serveur a signalé une erreur."))
    return data


def _scope(settings):
    document = settings["document"]
    return {"document_id": document["document_id"], "generation_id": document["generation"]} if document else {}


def _input_schema(tool):
    schema = tool["inputSchema"]
    current = schema["properties"]["request"]
    if "$ref" in current:
        current = schema["$defs"][current["$ref"].rsplit("/", 1)[-1]]
    return current["properties"]


def _arguments(tool):
    values = {}
    for name, data in _input_schema(tool).items():
        if name in {"document_id", "generation_id"}:
            continue
        key = f"mcp-argument-{tool['name']}-{name}"
        kind = data.get("type")
        default = data.get("default")
        if kind == "integer":
            values[name] = st.number_input(name, min_value=data.get("minimum", 1),
                                           max_value=data.get("maximum"), value=default, key=key)
        elif kind == "boolean":
            values[name] = st.checkbox(name, value=bool(default), key=key)
        elif kind == "array":
            raw = st.text_input(name, help="Identifiants séparés par des virgules.", key=key)
            values[name] = [part.strip() for part in raw.split(",") if part.strip()]
        elif "enum" in data:
            values[name] = st.selectbox(name, data["enum"], index=data["enum"].index(default), key=key)
        else:
            raw = st.text_input(name, value=default or "", max_chars=data.get("maxLength", 2000), key=key)
            values[name] = raw if raw or "anyOf" not in data else None
    return values


def _service_status(port):
    def probe(address):
        try:
            with urlopen(address, timeout=3) as response:
                return f"HTTP {response.status}"
        except OSError:
            return "Injoignable depuis cette session"

    rows = {"Qdrant Local": "Copie préparée à la demande" if (SOURCE / "qdrant" / "meta.json").is_file() else "Index absent",
            "Qdrant Server": probe(f"http://127.0.0.1:{port}/readyz") if port else "Port de diagnostic non configuré",
            "Ollama": probe("http://127.0.0.1:11434/api/version"),
            "Tesseract": "Exécutable détecté" if shutil.which("tesseract") else "Exécutable absent du PATH"}
    if mcp_client.compose_enabled():
        rows.pop("Qdrant Local")
        rows["Qdrant Server"] = probe(f"{qdrant_server_url()}/readyz")
        rows["Ollama"] = probe(f"{ollama_host().rstrip('/')}/api/version")

    from huggingface_hub import try_to_load_from_cache

    for label, model in (("BGE-M3", "BAAI/bge-m3"), ("CLIP", "sentence-transformers/clip-ViT-B-32"),
                         ("Reranking", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")):
        try:
            found = isinstance(try_to_load_from_cache(model, "config.json"), str)
        except OSError:
            found = False
        rows[label] = "Configuration en cache" if found else "Cache non confirmé"
    return rows


def run_suite(suite):
    args = ["-B", "-m", "unittest"] + ([suite, "-v"] if suite else ["discover", "-s", "tests", "-p", "test_*.py", "-v"])
    start = perf_counter()
    try:
        result = subprocess.run([str(mcp_client.LAB1_PYTHON), *args], cwd=mcp_client.PROJECT_ROOT,
                                capture_output=True, timeout=180 if suite else global_test_timeout())
    except subprocess.TimeoutExpired:
        return {"statut": "délai dépassé", "secondes": round(perf_counter() - start, 2)}
    except OSError:
        return {"statut": "erreur", "secondes": round(perf_counter() - start, 2),
                "journal": "Impossible de lancer les tests avec Python Lab1."}
    log = (result.stdout + b"\n" + result.stderr).decode("utf-8", errors="replace")
    totals = re.findall(r"Ran (\d+) tests?", log)
    finish = next((line for line in reversed(log.splitlines()) if re.match(r"^(OK|FAILED)\b", line)), "")
    counts = {key.strip(): int(value) for key, value in re.findall(r"([a-z_ ]+)=(\d+)", finish)}
    total = int(totals[-1]) if totals else None
    failed = counts.get("failures", 0) + counts.get("unexpected successes", 0)
    errors, skipped = counts.get("errors", 0), counts.get("skipped", 0)
    return {"statut": "réussi" if result.returncode == 0 else "erreur", "secondes": round(perf_counter() - start, 2),
            "réussis": None if total is None else total - failed - errors - skipped - counts.get("expected failures", 0),
            "échecs": failed, "erreurs": errors, "ignorés": skipped,
            "journal": SENSITIVE.sub("[masqué]", "\n".join(log.splitlines()[-30:]))}


def _public(value):
    if isinstance(value, str):
        return SENSITIVE.sub("[masqué]", value)
    if isinstance(value, dict):
        return {key: _public(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_public(item) for item in value]
    return value


def _record(settings, receipts, label, method, arguments=None, *, scoped=False):
    require_permission("diagnostics:run")
    with st.spinner("Échange MCP en cours…"):
        receipts[label] = perform(method, arguments or {}, settings, scoped)
    receipts["last"] = receipts[label]
    return receipts[label]


def _diagnostic(settings, receipts):
    with st.expander("Diagnostic MCP", expanded=True):
        with st.container(horizontal=True):
            for label, key, method in (
                ("Tester la connexion MCP", "connection", "initialize"),
                ("Initialiser la session", "initialization", "initialize"),
                ("Vérifier la disponibilité", "availability", "availability"),
                ("Découvrir les capacités", "discovery", "discover"),
            ):
                if st.button(label, key=f"mcp-diag-{key}"):
                    scoped = key == "discovery" and settings["agentic"] and settings["backend"] != "Compose"
                    _show_receipt(_record(settings, receipts, key, method, scoped=scoped))
            if st.button("Fermer la session", key="mcp-close"):
                receipts.clear()
                st.success("Relevés de session effacés. Le client est fermé après chaque opération.")
        handshake = receipts.get("initialization") or receipts.get("connection") or {}
        protocol = handshake.get("result", {})
        discovery = receipts.get("discovery", {}).get("result", {})
        server = protocol.get("server", {})
        st.write({"SDK MCP": version("mcp"), "serveur": server.get("name", "À relever"),
                  "version du serveur": server.get("version", "À relever"),
                  "protocole négocié": protocol.get("protocol", "À relever"),
                  "transport": "HTTP sur socket Unix" if settings["backend"] == "Compose" else "STDIO", "client": "Fermé entre les appels",
                  "backend sélectionné": settings["backend"]})
        if "tools" in discovery:
            st.write({"outils": len(discovery["tools"]), "ressources": len(discovery["resources"]),
                      "modèles de ressources": len(discovery["templates"]), "prompts": len(discovery["prompts"])})
        else:
            st.caption("Lancez la découverte pour charger les schémas et les listes du serveur.")
        if "availability" in receipts and _loose_status(receipts["availability"]) == "réussi":
            st.success("Le serveur MCP a répondu à la demande de liste des outils.")
    return discovery


def _display_tool(receipt, agentic=False):
    data = _show_receipt(receipt)
    if receipt["arguments"].get("name"):
        st.caption(receipt["arguments"]["name"])
    result = data.get("structuredContent") or {}
    if not result:
        return
    if agentic:
        status = result.get("status")
        if status == "published" and result.get("answer"):
            st.success("Réponse publiée")
            st.write(_public(result["answer"]))
        elif status == "clarification":
            st.info("Clarification")
            st.write(_public(result.get("clarification")))
        elif status == "abstention":
            st.warning(f"Abstention · {result.get('reason') or 'preuves insuffisantes'}")
        elif _loose_status(receipt) == "délai dépassé":
            st.warning("Délai dépassé")
        else:
            st.error("Erreur technique")
        st.write({"outils utilisés": result.get("tools", []), "nœuds": result.get("nodes", []),
                  "citations": result.get("citations", [])})
    items = result.get("evidence" if agentic else "items") or []
    if items:
        st.dataframe(_public(items), width="stretch", hide_index=True)
    elif not agentic and _loose_status(receipt) == "réussi":
        st.info("Aucun résultat pour cette recherche.")
    if result.get("warnings"):
        st.warning(" · ".join(_public(result["warnings"])))
    with st.expander("Arguments et résultat JSON"):
        st.json(_public({"arguments": receipt["arguments"], "résultat": result}), expanded=False)


def _uri(template, settings, parameter=None):
    for name, value in _scope(settings).items():
        token = "{doc}" if name == "document_id" else "{gen}"
        template = template.replace(token, quote(value, safe=""))
    if parameter is not None:
        for token in ("{id}", "{page}"):
            template = template.replace(token, quote(parameter, safe=""))
    return template


def _resource_kind(template):
    return template.partition("/generations/{gen}/")[2].split("/", 1)[0]


def _functional_tests(settings, kind):
    discovery = perform("discover", {}, settings)["result"]
    if "tools" not in discovery:
        return [("Découverte", "erreur", 0)]
    document = settings["document"]
    records = json.loads((_document_directory(document)[1] / "records.json").read_bytes()) if document else []
    first = {category: next((item for item in records if item["type"] == category), None)
             for category in ("texte", "tableau", "image")}
    if kind == "tools":
        probes = [(name, "tools/call", {"name": name, "arguments": {
            "request": _scope(settings) | {"question": "EV-12 capacité"}}}, True)
                  for name in ("search_text", "search_images", "search_tables", "search_hybrid")]
        for name, field, record in (("extract_ocr", "image_ids", first["image"]),
                                    ("get_evidence", "evidence_ids", first["texte"] or first["tableau"])):
            if record:
                probes.append((name, "tools/call", {"name": name, "arguments": {
                    "request": _scope(settings) | {field: [record["id"]]}}}, True))
            else:
                probes.append((name, None, {}, True))
    elif kind == "resources":
        probes = [("Catalogue", "resources/read", {"uri": CATALOG}, True)]
        lookup = {"pages": first["texte"] or first["tableau"] or first["image"], "passages": first["texte"],
                  "tables": first["tableau"], "images": first["image"], "evidence": first["texte"]}
        for item in discovery["templates"]:
            template = item["uriTemplate"]
            category = _resource_kind(template)
            record = lookup.get(category)
            if category == "metadata" or record:
                value = (str(record["page"] if category == "pages" else record["id"]) if record else None)
                probes.append((category, "resources/read", {"uri": _uri(template, settings, value)}, True))
            else:
                probes.append((category, None, {}, True))
    elif kind == "prompts":
        probes = []
        for prompt in discovery["prompts"]:
            reference = "P04-IMG01" if prompt["name"] == "analyse_schema" else "P04-TAB01"
            args = {argument["name"]: reference if argument["name"] == "reference" else "Équipement SAN"
                    for argument in prompt["arguments"]}
            probes.append((prompt["name"], "prompts/get", {"name": prompt["name"], "arguments": args}, False))
    else:
        probes = [(AGENT, "tools/call", {"name": AGENT, "arguments": {"request": _scope(settings) | {
            "question": "Comment faire ?"}}}, True)]
    results = []
    for label, method, args, scoped in probes:
        if method is None:
            results.append((label, "ignoré", 0))
        else:
            response = perform(method, args, settings, scoped)
            results.append((label, _loose_status(response), response["seconds"]))
    return results


def render_mcp_test():
    require_permission("diagnostics:run")
    st.title("Diagnostic MCP")
    compose = mcp_client.compose_enabled()
    st.caption("Service MCP Compose sur socket Unix." if compose
               else "Échanges STDIO sur une copie de diagnostic. Chaque opération ouvre et ferme son propre client.")
    catalog = _visible_catalog()
    with st.expander("Configuration", expanded=True):
        agentic = compose or st.checkbox(
            "Activer le RAG agentique via MCP (mode test)", value=False, key="mcp-agentic",
            help="Autorise le test LangGraph et la découverte de l’outil run_agentic_rag pour ce périmètre.",
        )
        with st.container(horizontal=True):
            backend = "Compose" if compose else st.radio("Backend Qdrant", ("Local", "Server"), key="mcp-backend")
            document_id = st.selectbox("Document autorisé", list(catalog), key="mcp-document",
                                       format_func=lambda key: catalog[key]["name"])
            document = catalog.get(document_id)
            st.selectbox("Génération autorisée", [document["generation"]] if document else [], key="mcp-generation")
        with st.container(horizontal=True):
            if compose:
                search_timeout, generation_timeout = 100, 120
            else:
                search_timeout = st.selectbox("Budget de recherche de l’agent (s)", (60, 100, 120, 180), index=1)
                generation_timeout = st.selectbox("Délai Ollama de l’agent (s)", (60, 120, 180), index=1,
                                                  key="mcp-generation-timeout")
            session_timeout = st.selectbox("Délai de session MCP (s)", (30, 60, 120, 195), index=3)
        port = _diagnostic_port()
        if backend == "Server" and port is None:
            st.warning("Le port Server isolé est à configurer au lancement de Streamlit.")
        if not compose:
            st.caption(f"OCR documentaire : {SPECS['extract_ocr'][1]} s côté serveur. "
                       f"Budget de session agentique : au moins {search_timeout + 2 * generation_timeout + 30} s. "
                       "Le serveur MCP accepte un délai Ollama de 180 s maximum.")
        settings = dict(backend=backend, document=document, port=port, agentic=agentic,
                        search_timeout=search_timeout, generation_timeout=generation_timeout,
                        session_timeout=session_timeout)
        signature = (backend, document_id, catalog, current_user(), port, agentic,
                     search_timeout, generation_timeout, session_timeout)
        if st.session_state.get("mcp_config_signature") != signature:
            st.session_state[STATE] = {}
            st.session_state["mcp_config_signature"] = signature
        receipts = st.session_state.setdefault(STATE, {})
        if st.button("Vérifier les services", key="mcp-services"):
            require_permission("diagnostics:run")
            receipts["services"] = _service_status(port)
        if "services" in receipts:
            st.json(receipts["services"], expanded=True)
    discovery = _diagnostic(settings, receipts)
    tools = {item["name"]: item for item in discovery.get("tools", [])}
    with st.expander("Test MCP Tools", expanded=True):
        name = st.selectbox("Outil documentaire", [name for name in tools if name != AGENT], key="mcp-tool")
        if name:
            st.caption(f"{tools[name].get('description', '')} · Délai d’outil serveur : {SPECS[name][1]} s")
            args = _arguments(tools[name])
            if st.button("Exécuter l’outil MCP", key="mcp-execute-tool"):
                _record(settings, receipts, "tool_result", "tools/call",
                        {"name": name, "arguments": {"request": _scope(settings) | args}}, scoped=True)
        if "tool_result" in receipts:
            _display_tool(receipts["tool_result"])
    with st.expander("Test MCP Resources"):
        if st.button("Lister les ressources et leurs modèles", key="mcp-list-resources"):
            discovery = _record(settings, receipts, "discovery", "discover", scoped=agentic and not compose)["result"]
            st.json({key: discovery.get(key, []) for key in ("resources", "templates")}, expanded=False)
        templates = {"catalog": CATALOG} if discovery.get("resources") else {}
        templates.update({_resource_kind(item["uriTemplate"]): item["uriTemplate"]
                          for item in discovery.get("templates", [])})
        kind = st.selectbox("Type de ressource", list(templates), format_func=TITLES.get, key="mcp-resource")
        if kind:
            parameter = (st.text_input("Numéro de page" if kind == "pages" else "Identifiant documentaire",
                                       key=f"mcp-resource-{kind}") if kind not in {"catalog", "metadata"} else None)
            uri = _uri(templates[kind], settings, parameter)
            st.code(uri)
            if st.button("Lire la ressource", key="mcp-read-resource"):
                _record(settings, receipts, "resource_result", "resources/read",
                        {"uri": uri}, scoped=not compose or kind != "catalog")
        if "resource_result" in receipts:
            resource = _show_receipt(receipts["resource_result"])
            for content in resource.get("contents", []):
                st.caption(content["uri"])
                st.code(_public(content.get("text", "")), language="json" if content.get("mimeType") == "application/json" else None)
    with st.expander("Test MCP Prompts"):
        if st.button("Découvrir les prompts", key="mcp-list-prompts"):
            discovery = _record(settings, receipts, "discovery", "discover", scoped=agentic and not compose)["result"]
        prompts = {item["name"]: item for item in discovery.get("prompts", [])}
        name = st.selectbox("Prompt", list(prompts), key="mcp-prompt")
        if name:
            st.caption(prompts[name].get("description", ""))
            args = {arg["name"]: st.text_area(arg["name"], help=arg.get("description"),
                                            key=f"mcp-prompt-{name}-{arg['name']}")
                    for arg in prompts[name]["arguments"]}
            if st.button("Récupérer le prompt", key="mcp-get-prompt"):
                _record(settings, receipts, "prompt_result", "prompts/get", {"name": name, "arguments": args})
        if "prompt_result" in receipts:
            for item in _show_receipt(receipts["prompt_result"]).get("messages", []):
                st.caption(item["role"])
                st.code(_public(item["content"]["text"]))
    with st.expander("Test MCP avec LangGraph"):
        st.info("La publication d’une réponse réelle reste non validée.")
        if agentic and AGENT in tools:
            args = _arguments(tools[AGENT])
            if st.button("Exécuter le RAG agentique via MCP", key="mcp-run-agent"):
                _record(settings, receipts, "agent_result", "tools/call",
                        {"name": AGENT, "arguments": {"request": _scope(settings) | args}}, scoped=True)
        elif compose:
            st.caption("Lancez la découverte des capacités pour charger l’outil agentique.")
        else:
            st.caption("Cochez « Activer le RAG agentique via MCP (mode test) », puis relancez la découverte.")
        if "agent_result" in receipts:
            _display_tool(receipts["agent_result"], agentic=True)
    with st.expander("Requêtes et réponses MCP"):
        st.caption("Représentation pédagogique d’un résultat du SDK. Les trames JSON-RPC brutes ne sont pas capturées.")
        transport = "socket Unix" if compose else "STDIO"
        st.text(f"Streamlit → Client MCP → {transport} → Serveur MCP → Streamlit")
        if "last" in receipts:
            st.json(_public(receipts["last"]), expanded=False)
    with st.expander("Tests automatiques"):
        if st.button("Tester la connexion MCP", key="mcp-smoke-connection"):
            _show_receipt(_record(settings, receipts, "connection", "initialize"))
        st.caption("Le test LangGraph utilise une question de clarification.")
        if not compose and not agentic:
            st.caption("Activez le RAG agentique dans Configuration pour lancer le test.")
        for label, kind in (("MCP Tools", "tools"), ("MCP Resources", "resources"),
                            ("MCP Prompts", "prompts"), ("MCP avec LangGraph", "agent")):
            if st.button("Tester " + label, key=f"mcp-smoke-{kind}", disabled=kind == "agent" and not agentic):
                require_permission("diagnostics:run")
                with st.spinner("Tests MCP en cours…"):
                    try:
                        results = _functional_tests(settings, kind)
                    except (OSError, ValueError, KeyError):
                        results = [("Vérification du catalogue ou du client", "erreur", 0)]
                receipts["smoke"] = [{"test": name, "statut": status, "secondes": round(seconds, 2)}
                                     for name, status, seconds in results]
        if "smoke" in receipts:
            rows = receipts["smoke"]
            st.write({status: sum(row["statut"] == status for row in rows)
                      for status in ("réussi", "erreur", "ignoré", "délai dépassé")})
            st.dataframe(rows, hide_index=True)
        if not compose:
            for label, suite in (("Exécuter les tests unitaires MCP", "test_mcp"),
                                 ("Exécuter les tests de l’agent", "test_agent"),
                                 ("Exécuter tous les tests du projet", None)):
                if st.button(label, key=f"mcp-suite-{suite}"):
                    require_permission("diagnostics:run")
                    with st.spinner("Tests Lab1 en cours…"):
                        receipts["suite"] = run_suite(suite)
            if "suite" in receipts:
                st.json({key: value for key, value in receipts["suite"].items() if key != "journal"})
                with st.expander("Journal des tests"):
                    st.code(receipts["suite"].get("journal", ""))
