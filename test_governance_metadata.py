
"""Tests des métadonnées de gouvernance."""

import tempfile

from pathlib import Path

from core.governance import metadata

from core.governance.policy import (
    can_access_document,
)


def main():

    admin = {
        "id": 1,
        "role": "admin",
    }

    technicien = {
        "id": 2,
        "role": "technicien",
    }

    original_path = metadata.DB_PATH

    with tempfile.TemporaryDirectory() as directory:

        metadata.DB_PATH = (
            Path(directory) / "governance.db"
        )

        try:

            # Test 1 : Création des métadonnées.

            record = metadata.set_document_metadata(
                admin,
                document_id="doc-test-001",
                classification="internal",
                owner_id=1,
                retention_days=365,
            )

            assert record["classification"] == "internal"

            print("[OK] Metadonnees creees")


            # Test 2 : Lecture.

            record = metadata.get_document_metadata(
                "doc-test-001"
            )

            assert record["owner_id"] == 1

            print("[OK] Metadonnees recuperees")


            # Test 3 : Modification.

            created_at = record["created_at"]

            record = metadata.set_document_metadata(
                admin,
                document_id="doc-test-001",
                classification="confidential",
                owner_id=1,
                retention_days=730,
            )

            assert record["classification"] == "confidential"

            assert record["created_at"] == created_at

            print("[OK] Metadonnees modifiees")


            # Test 4 : Enrichissement documentaire.

            document = metadata.enrich_document({
                "document_id": "doc-test-001",
                "name": "manuel.pdf",
            })

            assert document["classification"] == "confidential"

            print("[OK] Document enrichi")


            # Test 5 : Autorisation administrateur.

            assert can_access_document(
                admin,
                document
            )

            print("[OK] Acces administrateur autorise")


            # Test 6 : Refus technicien.

            assert not can_access_document(
                technicien,
                document
            )

            print("[OK] Acces technicien refuse")


            # Test 7 : Modification non autorisee.

            try:

                metadata.set_document_metadata(
                    technicien,
                    document_id="doc-test-001",
                    classification="public",
                    owner_id=2,
                )

            except PermissionError:

                print("[OK] Modification interdite bloquee")

            else:

                raise AssertionError(
                    "Modification non autorisee."
                )


            # Test 8 : Document inconnu.

            unknown = metadata.enrich_document({
                "document_id": "unknown"
            })

            assert unknown["classification"] is None

            assert not can_access_document(
                admin,
                unknown
            )

            print("[OK] Document non classifie protege")


            # Test 9 : Consultation administrative.

            records = metadata.list_document_metadata(
                admin
            )

            assert len(records) == 1

            print("[OK] Liste des metadonnees")

        finally:

            metadata.DB_PATH = original_path

    print("Tous les tests sont valides.")


if __name__ == "__main__":
    main()
 