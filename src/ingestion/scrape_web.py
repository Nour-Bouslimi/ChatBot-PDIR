"""Téléchargement des sources en ligne listées dans data/sources.yaml.

- type web : télécharge la page (cache dans data/raw/web/<id>.html) puis extrait
             le texte principal (sans menus, bannières ni pied de page) avec trafilatura.
- type pdf avec url : télécharge le PDF dans data/raw/pdf/<id>.pdf puis extrait
             le texte page par page avec load_pdf.

Sortie : data/processed/<id>.json pour chaque source.

Usage :
    python -m src.ingestion.scrape_web                 # toutes les sources en ligne
    python -m src.ingestion.scrape_web ube-se-loger    # une ou plusieurs sources (par id)
    python -m src.ingestion.scrape_web --force         # ignore le cache et retélécharge
"""
import json
import re
import sys
import time
from pathlib import Path

import requests
import trafilatura
import yaml

from src.ingestion.load_pdf import extract_pdf

SOURCES = Path("data/sources.yaml")
RAW_WEB = Path("data/raw/web")
RAW_PDF = Path("data/raw/pdf")
OUT_DIR = Path("data/processed")

HEADERS = {"User-Agent": "ChatBot-PDIR/0.1 (projet etudiant Polytech Dijon)"}
DELAY = 1.0          # secondes entre deux requêtes, pour ne pas surcharger les sites
MIN_CHARS = 300      # en dessous : page probablement vide ou réduite à des liens
RETRY_WAITS = [5, 15, 30]   # secondes d'attente avant chaque nouvel essai (ex. campusfrance.org limite le débit)
RETRY_STATUS = {429, 500, 502, 503, 504}

# Début de blocs parasites que trafilatura garde : on coupe le texte à partir de là
BOILERPLATE_MARKERS = [
    "Accessibilité\n\nModes d'accessibilité",   # widget d'accessibilité des sites Crous
]


def strip_boilerplate(text: str) -> str:
    for marker in BOILERPLATE_MARKERS:
        i = text.find(marker)
        if i >= 0:
            text = text[:i]
    # Menu de navigation gardé en tête de certaines pages (polytech.ube.fr) : on repart du 1er titre
    if text.startswith("Aller au contenu"):
        m = re.search(r"^#", text, re.M)
        if m:
            text = text[m.start():]
    return text.strip()


def download(url: str, dest: Path, force: bool) -> bytes:
    """Télécharge url dans dest, sauf si déjà en cache. Réessaie en cas d'erreur temporaire."""
    if dest.exists() and not force:
        return dest.read_bytes()
    for attempt, wait in enumerate([0] + RETRY_WAITS):
        time.sleep(wait)
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            if resp.status_code not in RETRY_STATUS:
                break
        except requests.Timeout:
            if attempt == len(RETRY_WAITS):
                raise
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    time.sleep(DELAY)
    return resp.content

#cette fonction permet de télécharger une page web à partir d'une URL, puis d'extraire le texte principal ou le texte page par page selon le type de source. Elle retourne un dictionnaire contenant les informations extraites.
def scrape_web(src: dict, force: bool) -> dict:
    html = download(src["url"], RAW_WEB / f"{src['id']}.html", force).decode("utf-8", errors="replace")
    text = trafilatura.extract(
        html,
        output_format="markdown",   # garde les titres (#) : utile pour découper par section
        include_tables=True,
        include_links=False,
        favor_recall=True,          # préfère garder un peu trop de texte que d'en perdre
    ) or ""
    meta = trafilatura.extract_metadata(html)
    return {
        "source_id": src["id"],
        "type": "web",
        "url": src["url"],
        "title": meta.title if meta and meta.title else "",
        "pages": [{"page": None, "text": strip_boilerplate(text)}],
    }

#cette fonction permet de télécharger un fichier PDF à partir d'une URL, puis d'extraire le texte page par page. Elle retourne un dictionnaire contenant les informations extraites.
def scrape_pdf(src: dict, force: bool) -> dict:
    path = RAW_PDF / f"{src['id']}.pdf"
    content = download(src["url"], path, force)
    if not content.startswith(b"%PDF"):
        raise ValueError("le fichier téléchargé n'est pas un PDF")
    data = extract_pdf(path)
    data.update({"source_id": src["id"], "url": src["url"]})
    return data


def main(args: list[str]) -> None:
    force = "--force" in args
    ids = [a for a in args if not a.startswith("--")]

    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]
    # Les fichiers Excel en ligne ont leur propre script (load_calendar_xlsx.py)
    online = [s for s in sources if s.get("url") and s["type"] != "xlsx" and (not ids or s["id"] in ids)]
    for d in (RAW_WEB, RAW_PDF, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    ok, short, failed = [], [], []
    for i, src in enumerate(online, start=1):
        prefix = f"[{i:2}/{len(online)}] {src['id']:40}"
        try:
            data = scrape_pdf(src, force) if src["type"] == "pdf" else scrape_web(src, force)
        except Exception as e:  # une source en erreur ne doit pas bloquer les autres
            print(f"{prefix} ✗ {type(e).__name__}: {e}")
            failed.append(src["id"])
            continue

        nb_chars = sum(len(p["text"]) for p in data["pages"])
        (OUT_DIR / f"{src['id']}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if nb_chars < MIN_CHARS:
            print(f"{prefix} ⚠ seulement {nb_chars} caractères")
            short.append(src["id"])
        else:
            print(f"{prefix} ✓ {nb_chars} caractères")
            ok.append(src["id"])

    print(f"\nBilan : {len(ok)} OK, {len(short)} trop courtes, {len(failed)} en erreur")
    if short:
        print("  Trop courtes (à vérifier / retirer de sources.yaml) :", ", ".join(short))
    if failed:
        print("  En erreur :", ", ".join(failed))


if __name__ == "__main__":
    main(sys.argv[1:])
