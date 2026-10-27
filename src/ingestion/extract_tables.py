"""Extraction des tableaux en image des PDF avec un modèle de vision local (Ollama).

Certaines pages (ex. grilles Erasmus+ du Forum, p.16-19) contiennent des tableaux
insérés en image : load_pdf n'en extrait aucun texte. Ce script :
  1. rend chaque page listée dans `image_pages` (data/sources.yaml) en PNG ;
  2. demande au modèle de vision de transcrire les tableaux en Markdown ;
  3. écrit data/processed/<id>_tables.json (même format que load_pdf)
     et data/processed/review/<id>_p<N>.md pour la vérification humaine.

⚠ Un modèle de vision peut se tromper sur un chiffre : chaque transcription doit être
  relue et comparée à l'image avant d'être indexée (champ "verified").

Usage :
    python -m src.ingestion.extract_tables            # transcrit les pages pas encore traitées
    python -m src.ingestion.extract_tables --force    # retranscrit toutes les pages
    python -m src.ingestion.extract_tables --verified # après relecture/correction des .md :
                                                      # reconstruit le JSON et marque verified=true
"""
import json
import sys
from pathlib import Path

import ollama
import pymupdf
import yaml

SOURCES = Path("data/sources.yaml")
CONFIG = Path("config.yaml")
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
REVIEW_DIR = OUT_DIR / "review"

PROMPT = """Cette image est une page d'une présentation officielle de l'Université Bourgogne Europe.
Transcris en Markdown le titre de la page et CHAQUE tableau qu'elle contient.

Règles :
- Recopie exactement les nombres, montants (€) et libellés, sans rien calculer ni inventer.
- Garde la structure : une ligne Markdown par ligne du tableau, avec le même nombre de colonnes
  que l'image. Si une cellule est fusionnée sur plusieurs lignes ou colonnes, répète sa valeur
  dans chaque cellule concernée.
- Si les en-têtes de colonnes ont plusieurs niveaux, combine-les dans un seul en-tête par colonne
  (ex. « Non boursier – Sans complément Inclusion »), pour que chaque montant reste associé
  à toutes ses catégories.
- Recopie aussi les notes de bas de tableau (lignes commençant par * ou **).
- Si un élément est illisible, écris [illisible] plutôt que de deviner.
- Réponds uniquement avec le Markdown, sans commentaire."""


def render_page(pdf: Path, page: int, dpi: int) -> bytes:
    with pymupdf.open(pdf) as doc:
        return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png")


def transcribe(png: bytes, model: str, num_ctx: int) -> str:
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT, "images": [png]}],
        options={"temperature": 0, "num_ctx": num_ctx},
    )
    return resp["message"]["content"].strip()


def main(verified: bool, force: bool) -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["vision"]
    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    for src in (s for s in sources if s.get("image_pages")):
        pdf = RAW_DIR / src["file"]
        pages = []
        for n in src["image_pages"]:
            review = REVIEW_DIR / f"{src['id']}_p{n}.md"
            if verified or (review.exists() and not force):
                # Déjà transcrite (et éventuellement corrigée par un humain) : le .md fait foi
                if not review.exists():
                    print(f"  ✗ {review} manquant")
                    continue
                text = review.read_text(encoding="utf-8").strip()
            else:
                print(f"{src['id']} p{n} → {config['model']}…", flush=True)
                try:
                    text = transcribe(render_page(pdf, n, config["dpi"]), config["model"], config["num_ctx"])
                except ollama.ResponseError as e:  # une page en échec ne doit pas bloquer les autres
                    print(f"  ✗ échec : {e}")
                    continue
                review.write_text(text, encoding="utf-8")
                print(f"  ✓ {len(text)} caractères → {review}")
            pages.append({
                "page": n,
                "text": text,
                "extraction": f"vision:{config['model']}",
                "verified": verified,
            })

        out = OUT_DIR / f"{src['id']}_tables.json"
        data = {"source_id": src["id"], "type": "pdf_table", "file": pdf.name, "pages": pages}
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"✓ {out} (verified={verified})")

    if not verified:
        print("\nÀ faire : relire chaque fichier de data/processed/review/ en le comparant à la page du PDF,"
              "\ncorriger si besoin, puis relancer avec --verified.")


if __name__ == "__main__":
    main("--verified" in sys.argv[1:], "--force" in sys.argv[1:])
