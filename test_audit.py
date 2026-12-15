
"""Tests isolés du module de journalisation."""

import json
import tempfile
import logging

from pathlib import Path

from core.security import audit

def main():

    with tempfile.TemporaryDirectory() as directory:

        audit.AUDIT_PATH = (
            Path(directory) / "audit.jsonl"
        )

        try:

            admin = {
                "id": 1,
                "role": "admin",
            }

            technicien = {
                "id": 2,
                "role": "technicien",
            }

            audit.audit_event(
                "login",
                "success",
                user=admin,
            )

            audit.audit_event(
                "login",
                "denied",
            )

            audit.audit_event(
                "rag_query",
                "success",
                user=technicien,
                document_id="doc-test",
            )

            audit.audit_event(
                "mcp_call",
                "success",
                user=technicien,
                tool="run_agentic_rag",
            )

            audit.audit_event(
                "document_delete",
                "denied",
                user=technicien,
            )

            with audit.AUDIT_PATH.open(
                encoding="utf-8"
            ) as file:

                records = [
                    json.loads(line)
                    for line in file
                ]

            assert len(records) == 5

            print("[OK] Journal cree")
            print("[OK] Cinq evenements enregistres")

            assert records[0]["role"] == "admin"

            print("[OK] Role administrateur")

            assert records[3]["tool"] == "run_agentic_rag"

            print("[OK] Appel MCP enregistre")

            assert records[4]["status"] == "denied"

            print("[OK] Acces refuse enregistre")

            for record in records:

                assert "password" not in record
                assert "token" not in record

            print("[OK] Aucun champ secret")

            try:

                audit.audit_event(
                    "invalid_event",
                    "success"
                )

            except ValueError:

                print("[OK] Evenement invalide refuse")

            else:

                raise AssertionError(
                    "Evenement invalide accepte."
                )

        finally:

            logger = logging.getLogger(
                "maintidoc.audit"
            )

            for handler in list(logger.handlers):

                handler.close()
                logger.removeHandler(handler)

    print("Tous les tests sont valides.")

if __name__ == "__main__":
    main()