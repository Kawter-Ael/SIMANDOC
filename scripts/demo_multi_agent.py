
"""Démonstration locale du système Multi-Agent."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from core import agent
from core.agents.orchestrator import build_multi_agent_graph
from core.agents.tracing import operations
from core.governance import check_document_access
from tests.governance_fixture import governed_test_accounts


class DemoStore:
    """Fournir une table synthétique et un PDF sans utiliser Qdrant."""

    def __init__(self, source):
        self.source = source

        self.document = {
            "document_id": "demo-doc",
            "generation": "demo-gen",
            "source_pdf": source.name,
            "sha256": sha256(source.read_bytes()).hexdigest(),
            "name": "Fiche synthétique",
            "counts": {"text": 1, "images": 0}
        }

        self.table = {
            "id": "T1",
            "page": 1,
            "type": "tableau",
            "document_id": "demo-doc",
            "content_ref": "table/T1",
            "text": "Pressure: 3 bars.",
            "rows": [["Pressure"], ["3 bars."]]
        }

    def documents(self):
        return [self.document]

    def snapshot(self):
        return nullcontext()

    def load(self, document_id):
        assert document_id == self.document["document_id"]
        return [], [self.table], []

    def verify(self, document_id):
        assert document_id == self.document["document_id"]
        return []

    def resolve(self, reference):
        assert reference == self.source.name
        return self.source


def main():

    # 1. Arguments de la démonstration

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--trace",
        action="store_true",
        help="Activer les traces synthétiques LangSmith."
    )

    parser.add_argument(
        "--list-traces",
        action="store_true",
        help="Lister les traces LangSmith."
    )

    parser.add_argument(
        "--question",
        default="What is the pressure?",
        help="Question à poser sur le document synthétique."
    )

    options = parser.parse_args()

    if not options.trace:
        os.environ["LANGSMITH_TRACING"] = "false"

    # 2. Création du document synthétique

    with TemporaryDirectory() as directory, \
            governed_test_accounts(["demo-doc"]) as principal:

        source = Path(directory) / "synthetic.pdf"

        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((72, 72), "Pressure: 3 bars.")
            pdf.save(source)

        store = DemoStore(source)

        # 3. Construction du graphe Multi-Agent

        graph = build_multi_agent_graph(
            store,
            verify=lambda: check_document_access(
                principal,
                store.document
            )
        )

        query = options.question

        # 4. Initialisation et exécution

        initial_state = agent.initialize_state(
            query,
            "demo-doc",
            "demo-gen"
        )

        state = agent.invoke_agent(graph, initial_state)

        # 5. Résultat final

        print("\n========== RESULTAT FINAL ==========")

        print(json.dumps(
            state["final_result"],
            ensure_ascii=False,
            indent=2
        ))

        # 6. Réponse brute du modèle
        # Diagnostic local sur les données synthétiques

        print("\n========== REPONSE DU MODELE ==========")

        print(json.dumps(
            state.get("response"),
            ensure_ascii=False,
            indent=2,
            default=str
        ))

        # 7. Rapport de validation

        print("\n========== VALIDATION ==========")

        print(json.dumps(
            state.get("validation"),
            ensure_ascii=False,
            indent=2,
            default=str
        ))

        # 8. Contexte documentaire

        print("\n========== CONTEXTE ==========")

        print(json.dumps(
            state.get("context"),
            ensure_ascii=False,
            indent=2,
            default=str
        ))

        # 9. Traces des trois agents

        print("\n========== TRACES ==========")

        print(json.dumps(
            list(operations(state["trace"])),
            ensure_ascii=False,
            indent=2
        ))

        # 10. Graphe Mermaid

        print("\n========== GRAPHE ==========")

        print(agent.agent_graph_mermaid(graph))

    # 11. Transmission LangSmith

    if options.trace:
        from langchain_core.tracers.langchain import wait_for_all_tracers
        from core.agents.tracing import _client

        wait_for_all_tracers()
        _client().flush()

    # 12. Consultation des traces

    if options.list_traces:
        from langsmith import Client

        for run in Client().list_runs(
            project_name=os.getenv(
                "LANGSMITH_PROJECT",
                "MaintiDoc_SAN"
            ),
            is_root=True,
            limit=5
        ):
            print(run.name, run.id)

    return int(state["status"] != "answered")


if __name__ == "__main__":
    raise SystemExit(main())
