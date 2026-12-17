"""Conversion du calendrier annuel de Polytech Dijon (Excel en ligne) en chunks.

Le fichier (lien « détail des dates » de https://polytech.ube.fr/dates-de-rentree-3) a deux feuilles
utiles, avec une ligne par formation et par année :
  - « CAL cours et examens »     : 1er jour, fin du S1, cours du S2, fin de présence obligatoire…
  - « CAL suspensions de cours » : vacances, ou départ en stage à la place des vacances

Produit data/processed/polytech_calendrier.jsonl : un chunk par formation et par année, rédigé
en phrases (« Rentrée le mardi 1er septembre 2026… ») pour que la recherche et le LLM le comprennent,
plus un résumé des rentrées par année (1A à 5A), avec les étudiants et les apprentis côte à côte.

Usage :
    python -m src.ingestion.load_calendar_xlsx            # télécharge (cache data/raw/web/) puis convertit
    python -m src.ingestion.load_calendar_xlsx --force    # retélécharge le fichier
"""
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import openpyxl
import yaml

from src.ingestion.scrape_web import download

SOURCES = Path("data/sources.yaml")
RAW_DIR = Path("data/raw/web")
OUT_DIR = Path("data/processed")
SOURCE_ID = "polytech-calendrier-2026-2027"

FIRST_ROW = 6   # les lignes 1 à 5 sont les en-têtes

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
        "octobre", "novembre", "décembre"]

# Noms des formations tels qu'écrits dans le fichier → nom lisible
FORMATIONS = {
    "Cycle Préparatoire Intégré ingénieur": "Cycle préparatoire intégré (PeiP)",
    "Ingénieur diplômé spécialité Matériaux": "Spécialité Matériaux",
    "Ingénieur diplômé spécialité Matériaux / CND": "Spécialité Matériaux, option Contrôle Non Destructif (CND)",
    "Ingénieur diplômé spécialité Robotique": "Spécialité Robotique",
    "Ingénieur diplômé spécialité Robotique / Cobotique": "Spécialité Robotique, option Cobotique",
}


def fmt_date(value) -> str:
    """datetime → « mardi 1er septembre 2026 » ; texte (« néant »…) renvoyé tel quel."""
    if not isinstance(value, datetime):
        return str(value).strip() if value else ""
    day = "1er" if value.day == 1 else str(value.day)
    return f"{JOURS[value.weekday()]} {day} {MOIS[value.month - 1]} {value.year}"


def formation_label(raw: str) -> str:
    raw = " ".join(raw.split())
    if raw in FORMATIONS:
        return FORMATIONS[raw]
    raw = raw.replace("Ingénieur diplômé spécialité", "Spécialité").replace("intélligence", "intelligence")
    return re.sub(r"\s*-\s*", ", ", raw)


def year_label(formation: str, year) -> str:
    if formation.startswith("Master"):
        return f"Master {year}"
    n = int(year)
    if formation.startswith("Cycle préparatoire"):
        return f"{n}re année du cycle préparatoire (PeiP {n})" if n == 1 else f"{n}e année du cycle préparatoire (PeiP {n})"
    # Cycle ingénieur : 1re, 2e, 3e année = 3e, 4e, 5e année d'études
    rank = "1re" if n == 1 else f"{n}e"
    return f"{rank} année du cycle ingénieur ({n + 2}e année d'études)"


def period(start, end) -> str:
    """Une période de vacances ; si le fichier indique « Autre : à préciser », la période est
    remplacée par autre chose (stage), précisé dans la colonne motif."""
    if isinstance(start, datetime) and isinstance(end, datetime):
        return f"du {fmt_date(start)} au {fmt_date(end)}"
    return ""


def is_closed(cours: list) -> bool:
    # « NO » (non ouverte) est saisi tantôt dans la colonne Année, tantôt dans la colonne prévue
    return "NO" in (str(cours[1]).strip().upper(), str(cours[2] or "").strip().upper())


def build_text(formation: str, year: str, cours: list, susp: list) -> str:
    # cours : colonnes A à P de « CAL cours et examens » ; susp : colonnes A à K des suspensions
    if is_closed(cours):
        return f"Calendrier 2026-2027 de Polytech Dijon — {formation} : formation non ouverte en 2026-2027."
    alternance = "alternance" in str(cours[14] or "").lower()
    statut = "sous statut apprenti (alternance)" if alternance else "sous statut étudiant"
    head = f"Calendrier 2026-2027 de Polytech Dijon — {formation}, {year_label(formation, year)}, {statut}."

    lines = [head]
    if cours[3]:
        lines.append(f"Rentrée (premier jour de présence des étudiants) : {fmt_date(cours[3])}.")
    if cours[4]:
        lines.append(f"Fin des cours du 1er semestre : {fmt_date(cours[4])}.")
    if cours[5] and cours[6]:
        lines.append(f"Examens du 1er semestre : du {fmt_date(cours[5])} au {fmt_date(cours[6])}.")
    if cours[7] and cours[8]:
        lines.append(f"Cours du 2nd semestre : du {fmt_date(cours[7])} au {fmt_date(cours[8])}.")
    if cours[9] and cours[10]:
        lines.append(f"Examens du 2nd semestre (1re session) : du {fmt_date(cours[9])} au {fmt_date(cours[10])}.")
    if cours[11] and cours[12]:
        lines.append(f"Examens de 2e session : du {fmt_date(cours[11])} au {fmt_date(cours[12])}.")
    if cours[13]:
        lines.append(f"Fin de présence obligatoire (publication des résultats) : {fmt_date(cours[13])}.")

    vacances = [(name, period(susp[i], susp[i + 1]))
                for name, i in (("Toussaint", 2), ("Noël", 4), ("Hiver", 6), ("Printemps", 8))]
    found = [f"{name} {p}" for name, p in vacances if p]
    if found:
        lines.append("Suspension des cours (vacances, du dernier jour de cours au matin de la reprise) : "
                     + " ; ".join(found) + ".")
    motif = str(susp[10] or "").strip()
    if motif and not motif.lower().startswith(("alternance", "formation non ouverte")):
        # ex. « Stage ingénieur 6 mois : 08/02/2027 » : le stage remplace les vacances suivantes
        label, _, day = motif.partition(":")
        try:
            day = fmt_date(datetime.strptime(day.strip(), "%d/%m/%Y"))
        except ValueError:
            day = day.strip()
        lines.append(f"Départ en {label.strip().lower()} le {day} : pas de suspension des cours "
                     "après cette date (période de stage).")
    elif motif.lower().startswith("alternance :"):
        lines.append(motif[0].upper() + motif[1:])
    return "\n".join(lines)


def rentree_texts(rows: list[tuple]) -> dict[str, str]:
    """Résumé des rentrées par année : {"4A": "Rentrée 2026-2027… 4A… étudiant : … apprenti : …"}.
    « Quand est la rentrée de 4A ? » trouve ainsi toutes les dates dans un seul passage."""
    years: dict[str, dict] = {}
    for cours in rows:
        formation = formation_label(cours[0])
        if formation.startswith("Master") or is_closed(cours) or not cours[3]:
            continue
        prepa = formation.startswith("Cycle préparatoire")
        year = f"{int(cours[1]) + (0 if prepa else 2)}A"
        statut = "apprenti (alternance)" if "alternance" in str(cours[14] or "").lower() else "étudiant"
        entry = years.setdefault(year, {"label": year_label(formation, cours[1]), "dates": {}})
        entry["dates"].setdefault((statut, fmt_date(cours[3])), []).append(formation.removeprefix("Spécialité "))

    texts = {}
    for year, entry in sorted(years.items()):
        lines = [f"Rentrée 2026-2027 à Polytech Dijon — {year} : {entry['label']}. "
                 "Date de rentrée (premier jour de présence) selon le statut :"]
        lines += [f"- {year} sous statut {statut} : {day} ({' ; '.join(names)})."
                  for (statut, day), names in entry["dates"].items()]
        texts[year] = "\n".join(lines)
    return texts


def main(args: list[str]) -> None:
    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]
    src = next(s for s in sources if s["id"] == SOURCE_ID)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{SOURCE_ID}.xlsx"
    download(src["url"], path, "--force" in args)

    with warnings.catch_warnings():   # « Data Validation extension is not supported » : sans effet ici
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        cours_rows = list(wb["CAL cours et examens"].iter_rows(min_row=FIRST_ROW, max_col=16, values_only=True))
        susp_rows = list(wb["CAL suspensions de cours"].iter_rows(min_row=FIRST_ROW, max_col=11, values_only=True))

    chunks = []
    for cours, susp in zip(cours_rows, susp_rows):
        if not cours[0]:
            continue
        # Les deux feuilles ont les mêmes lignes : on vérifie qu'on associe bien la même formation
        if (cours[0], cours[1]) != (susp[0], susp[1]):
            sys.exit(f"✗ Lignes décalées entre les deux feuilles : {cours[0]} / {susp[0]}")
        formation = formation_label(cours[0])
        alternance = "alternance" in str(cours[14] or "").lower()
        chunk_id = f"{SOURCE_ID}_{len(chunks):02d}"
        chunks.append({
            "id": chunk_id,
            "text": f"{src['title']}\n{build_text(formation, cours[1], list(cours), list(susp))}",
            "source_id": SOURCE_ID,
            "public": src["public"],
            "theme": src["theme"],
            "page": None,
            "url": src["url"],
            "date": str(src["date"]),
            "title": src["title"],
            "section": formation if is_closed(cours) else
                       f"{formation} — année {cours[1]}" + (" (alternance)" if alternance else ""),
        })

    for year, text in rentree_texts([r for r in cours_rows if r[0]]).items():
        chunks.append({**chunks[0], "id": f"{SOURCE_ID}_rentree_{year}", "text": f"{src['title']}\n{text}",
                       "section": f"Rentrée {year}"})

    out = OUT_DIR / src["outputs"][0]
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    print(f"✓ {len(chunks)} chunks → {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
