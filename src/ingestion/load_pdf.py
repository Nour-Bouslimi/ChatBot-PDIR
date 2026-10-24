"""Extraction du texte des PDF de data/raw/pdf/ vers data/processed/ (un JSON par PDF).

Usage :
    python -m src.ingestion.load_pdf                 # tous les PDF
    python -m src.ingestion.load_pdf mon_fichier.pdf # un seul PDF
"""
import json
import sys
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw/pdf")
OUT_DIR = Path("data/processed")


def extract_pdf(path: Path) -> dict:
    """Retourne le texte page par page, en conservant le numéro de page pour les citations."""
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            pages.append({"page": i, "text": text})

    empty = sum(1 for p in pages if not p["text"])
    if empty:
        # Pages sans texte = probablement scannées (images) → OCR nécessaire
        print(f"  ⚠ {empty}/{len(pages)} page(s) sans texte dans {path.name}")

    return {"file": path.name, "type": "pdf", "pages": pages}


def main(names: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = [RAW_DIR / n for n in names] if names else sorted(RAW_DIR.glob("*.pdf"))
    if not files:
        print(f"Aucun PDF trouvé dans {RAW_DIR}/")
        return

    for path in files:
        data = extract_pdf(path)
        out = OUT_DIR / f"{path.stem}.json"
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        nb_chars = sum(len(p["text"]) for p in data["pages"])
        print(f"✓ {path.name} : {len(data['pages'])} pages, {nb_chars} caractères → {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
