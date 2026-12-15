
import json
from pathlib import Path

import fitz


# 1. Configuration des chemins
BASE_DIR = Path(__file__).resolve().parent

CORPUS_DIR = BASE_DIR / "corpus"
OUTPUT_DIR = BASE_DIR / "extracted"
IMAGE_DIR = OUTPUT_DIR / "images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# 2. Extraction d'un document PDF
def extract_pdf(pdf_path):
    records = []

    with fitz.open(pdf_path) as doc:

        for page_index, page in enumerate(doc):

            page_number = page_index + 1

            record = {
                "document_id": pdf_path.stem,
                "source": pdf_path.name,
                "page": page_number,
                "text": page.get_text(sort=True).strip(),
                "tables": [],
                "images": []
            }

            # 3. Extraction des tableaux
            try:
                tables = page.find_tables()

                for i, table in enumerate(tables.tables, 1):
                    record["tables"].append({
                        "table_id": (
                            f"{pdf_path.stem}_p{page_number}_t{i}"
                        ),
                        "rows": table.extract()
                    })

            except Exception as error:
                print(f"Table extraction warning: {error}")

            # 4. Extraction des images
            for i, img in enumerate(
                page.get_images(full=True), 1
            ):
                xref = img[0]

                pix = fitz.Pixmap(doc, xref)

                if pix.colorspace is None:
                    continue

                if pix.colorspace.n > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)

                if pix.width < 100 or pix.height < 100:
                    continue

                image_name = (
                    f"{pdf_path.stem}_p{page_number}_img{i}.png"
                )

                image_path = IMAGE_DIR / image_name

                pix.save(str(image_path))

                record["images"].append({
                    "image_id": image_path.stem,
                    "path": image_path.relative_to(
                        BASE_DIR
                    ).as_posix(),
                    "width": pix.width,
                    "height": pix.height
                })

            records.append(record)

    return records


# 5. Extraction de tout le corpus
def main():

    all_records = []
    pdf_files = sorted(CORPUS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise RuntimeError(
            "Aucun PDF trouvé dans fine_tuning/corpus"
        )

    for pdf_path in pdf_files:

        print(f"Extraction : {pdf_path.name}")

        records = extract_pdf(pdf_path)
        all_records.extend(records)

    # 6. Sauvegarde JSON
    output_file = OUTPUT_DIR / "corpus_extracted.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(
            all_records,
            f,
            ensure_ascii=False,
            indent=2
        )

    # 7. Statistiques
    total_tables = sum(
        len(r["tables"]) for r in all_records
    )

    total_images = sum(
        len(r["images"]) for r in all_records
    )

    print("\n========== EXTRACTION TERMINEE ==========")
    print(f"Documents : {len(pdf_files)}")
    print(f"Pages     : {len(all_records)}")
    print(f"Tableaux  : {total_tables}")
    print(f"Images    : {total_images}")
    print(f"Fichier   : {output_file}")


if __name__ == "__main__":
    main()
