
import argparse
import base64
import json
import random
import urllib.request
from pathlib import Path

from pydantic import BaseModel
from core.agent import Answer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "extracted" / "corpus_extracted.json"
)

OUTPUT_DIR = BASE_DIR / "dataset"

MODEL = "qwen3-vl:4b-instruct"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = """
Tu es MaintiDoc, un assistant documentaire specialise
dans la maintenance des reseaux informatiques.

Reponds uniquement a partir des preuves fournies.
Cite les sources et leurs numeros de page.
N'invente aucune information technique.
Distingue les hypotheses des faits confirmes.
Demande une clarification si les preuves sont
insuffisantes.
Ne propose aucune modification non autorisee.
Respecte le format JSON demande.
""".strip()


# ==========================================
# 2. SCHEMA DES EXEMPLES
# ==========================================

class Example(BaseModel):
    question: str
    response: Answer


class Batch(BaseModel):
    examples: list[Example]


# ==========================================
# 3. COMMUNICATION AVEC OLLAMA
# ==========================================

def call_ollama(prompt, image_path=None):

    message = {
        "role": "user",
        "content": prompt
    }

    if image_path is not None:

        image_data = base64.b64encode(
            image_path.read_bytes()
        ).decode("ascii")

        message["images"] = [image_data]

    payload = {
        "model": MODEL,
        "stream": False,
        "format": Batch.model_json_schema(),

        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            message
        ],

        "options": {
            "temperature": 0.3,
            "num_ctx": 8192,
            "num_predict": 2048
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        }
    )

    with urllib.request.urlopen(
        request,
        timeout=600
    ) as response:

        result = json.loads(response.read())

    batch = Batch.model_validate_json(
        result["message"]["content"]
    )

    return batch.examples


# ==========================================
# 4. CONSTRUCTION DU CONTEXTE
# ==========================================

def build_context(record, modality, item=None):

    page = record["page"]

    image_path = None

    if modality == "text":

        source_id = (
            f'{record["document_id"]}_p{page}'
        )

        evidence = record["text"]

    elif modality == "table":

        source_id = item["table_id"]

        evidence = json.dumps(
            item["rows"],
            ensure_ascii=False
        )

    elif modality == "image":

        source_id = item["image_id"]

        evidence = (
            "Analyser la figure jointe."
        )

        image_path = BASE_DIR / item["path"]

    else:

        raise ValueError(
            f"Modalite inconnue : {modality}"
        )

    context = (
        f"Source : {source_id}\n"
        f"Page : {page}\n"
        f"Preuve : {evidence}"
    )

    return source_id, context, image_path


# ==========================================
# 5. GENERATION DES QUESTIONS-REPONSES
# ==========================================

def generate_examples(
    record,
    modality,
    item,
    count
):

    source_id, context, image_path = (
        build_context(record, modality, item)
    )

    page = record["page"]

    prompt = f"""
Genere exactement {count} exemples
questions-reponses en francais.

Le domaine est la maintenance et le diagnostic
documentaire des reseaux informatiques.

Les utilisateurs cibles sont les techniciens
reseau et les administrateurs systemes.

MODALITE :
{modality}

CONTEXTE DOCUMENTAIRE :
{context}

REGLES :

1. Generer des questions realistes et distinctes.

2. Repondre uniquement selon les preuves.

3. Pour le texte, reprendre un passage complet
   justifiant directement la reponse.

4. Pour les tableaux, respecter exactement
   les valeurs et leurs unites.

5. Pour les images, analyser la figure jointe.

6. Ne jamais inventer une information.

7. Inclure des questions necessitant
   une clarification.

8. Ne proposer aucune modification non autorisee.

9. Le statut doit etre :
   answered ou needs_clarification.

10. Pour answered, citer exactement :
    id = {source_id}
    page = {page}

11. Pour needs_clarification :
    citations = []

12. Renseigner uncertainties si necessaire.

Retourner un objet JSON contenant examples.
"""

    generated = call_ollama(
        prompt,
        image_path
    )

    results = []

    for example in generated:

        answer = example.response

        # Verification de la question

        if not example.question.strip():
            continue

        # Verification de la reponse

        if not answer.answer.strip():
            continue

        # Verification des citations

        if answer.status == "answered":

            if not answer.citations:
                continue

            invalid_citation = any(
                citation.id != source_id
                or citation.page != page

                for citation in answer.citations
            )

            if invalid_citation:
                continue

        elif answer.citations:

            continue

        # Construction du message utilisateur

        user_content = [
            {
                "type": "text",
                "text": (
                    f"Question : {example.question}"
                    f"\n\n{context}"
                )
            }
        ]

        # Ajouter la figure si necessaire

        if image_path is not None:

            user_content.append({
                "type": "image",
                "image": item["path"]
            })

        # Format conversationnel multimodal

        training_example = {

            "document_id": record["document_id"],

            "source_id": source_id,

            "page": page,

            "modality": modality,

            "review_status": "pending",

            "messages": [

                {
                    "role": "system",

                    "content": [
                        {
                            "type": "text",
                            "text": SYSTEM_PROMPT
                        }
                    ]
                },

                {
                    "role": "user",

                    "content": user_content
                },

                {
                    "role": "assistant",

                    "content": [
                        {
                            "type": "text",
                            "text": (
                                answer.model_dump_json()
                            )
                        }
                    ]
                }
            ]
        }

        results.append(training_example)

    return results


# ==========================================
# 6. SAUVEGARDE JSONL
# ==========================================

def save_jsonl(path, records):

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )


# ==========================================
# 7. SUPPRESSION DES DOUBLONS
# ==========================================

def deduplicate(records):

    seen = set()

    unique_records = []

    for record in records:

        user_message = (
            record["messages"][1]
            ["content"][0]["text"]
        )

        key = " ".join(
            user_message.casefold().split()
        )

        if key not in seen:

            seen.add(key)

            unique_records.append(record)

    return unique_records


# ==========================================
# 8. SEPARATION DU DATASET
# ==========================================

def split_dataset(records):

    documents = sorted({

        record["document_id"]

        for record in records

    })

    if len(documents) < 3:

        raise RuntimeError(
            "Au moins trois documents sont requis."
        )

    # Melange reproductible

    random.Random(42).shuffle(documents)

    n_val = max(
        1,
        round(len(documents) * 0.15)
    )

    n_test = max(
        1,
        round(len(documents) * 0.15)
    )

    # Separation par document

    validation_docs = set(
        documents[:n_val]
    )

    test_docs = set(
        documents[n_val:n_val + n_test]
    )

    splits = {

        "train": [],

        "validation": [],

        "test": []

    }

    for record in records:

        document_id = record["document_id"]

        if document_id in validation_docs:

            splits["validation"].append(record)

        elif document_id in test_docs:

            splits["test"].append(record)

        else:

            splits["train"].append(record)

    print("\n===== SEPARATION DU DATASET =====")

    for name, data in splits.items():

        output_file = (
            OUTPUT_DIR
            / f"{name}_candidates.jsonl"
        )

        save_jsonl(
            output_file,
            data
        )

        print(
            f"{name}: {len(data)} exemples"
        )

    return splits


# ==========================================
# 9. PIPELINE PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Nombre maximal de pages"
    )

    parser.add_argument(
        "--count",
        type=int,
        default=3,
        help="Exemples par element"
    )

    args = parser.parse_args()

    if args.limit < 0 or args.count < 1:

        parser.error(
            "--limit doit etre positif ou nul "
            "et --count superieur a zero."
        )

    # Creer le dossier de sortie

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Verifier le corpus

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Corpus introuvable : {INPUT_FILE}"
        )

    # Charger les donnees extraites

    records = json.loads(
        INPUT_FILE.read_text(
            encoding="utf-8"
        )
    )

    if args.limit > 0:

        records = records[:args.limit]

    # Choisir le fichier de sortie

    filename = (

        "pilot.jsonl"

        if args.limit > 0

        else "raw_dataset.jsonl"

    )

    output_file = OUTPUT_DIR / filename

    dataset = []

    total_errors = 0

    print("\n===== GENERATION DU DATASET =====")

    print(
        f"Modele : {MODEL}",
        flush=True
    )

    print(
        f"Pages : {len(records)}",
        flush=True
    )

    print(
        f"Exemples par element : {args.count}",
        flush=True
    )

    # Parcourir les pages

    for index, record in enumerate(
        records,
        1
    ):

        print(
            f"\n[{index}/{len(records)}] "
            f"{record['document_id']} "
            f"- page {record['page']}",
            flush=True
        )

        tasks = []

        # Texte

        if record["text"].strip():

            tasks.append(
                ("text", None)
            )

        # Tableaux

        for table in record["tables"]:

            tasks.append(
                ("table", table)
            )

        # Images

        for image in record["images"]:

            tasks.append(
                ("image", image)
            )

        # Generation multimodale

        for modality, item in tasks:

            print(
                f"  {modality}: generation...",
                flush=True
            )

            try:

                examples = generate_examples(
                    record,
                    modality,
                    item,
                    args.count
                )

                previous_count = len(dataset)

                dataset.extend(examples)

                dataset = deduplicate(dataset)

                added = (
                    len(dataset) - previous_count
                )

                # Sauvegarde progressive

                save_jsonl(
                    output_file,
                    dataset
                )

                print(
                    f"  {modality}: "
                    f"{added} exemples candidats",
                    flush=True
                )

            except Exception as error:

                total_errors += 1

                print(
                    f"  ERREUR {modality}: {error}",
                    flush=True
                )

    # Statistiques finales

    print("\n===== GENERATION TERMINEE =====")

    print(
        f"Exemples : {len(dataset)}"
    )

    print(
        f"Erreurs : {total_errors}"
    )

    print(
        f"Fichier : {output_file}"
    )

    for modality in [
        "text",
        "table",
        "image"
    ]:

        total = sum(

            record["modality"] == modality

            for record in dataset

        )

        print(
            f"{modality}: {total}"
        )

    if not dataset:

        raise RuntimeError(
            "Aucun exemple genere."
        )

    # Separer uniquement le corpus complet

    if args.limit == 0:

        split_dataset(dataset)


# ==========================================
# 10. EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
