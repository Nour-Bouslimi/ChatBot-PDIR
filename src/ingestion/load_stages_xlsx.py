"""Conversion du tableau des conventions de stage à l'étranger en chunks anonymisés.

Produit dans data/processed/ :
  - stages_conventions.jsonl : un chunk par convention (entreprise, ville, pays, année, sujet…)
  - stages_par_pays.jsonl    : un chunk de synthèse par pays (nb de stages, villes, structures…)

Les colonnes personnelles (nom, prénom, mails) ne sont JAMAIS lues dans la sortie.

Usage :
    python -m src.ingestion.load_stages_xlsx [chemin.xlsx]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

DEFAULT_XLSX = Path("data/raw/private/Partenaires stages XS.xlsx")
OUT_DIR = Path("data/processed")
SOURCE_ID = "conventions-stages"
SOURCE_DATE = "2026-10-24"

# Colonnes conservées (tout le reste, dont les données personnelles, est ignoré)
KEEP = {
    "Libellé Etape": "etape",
    "Thématique": "thematique",
    "Sujet": "sujet",
    "Gratification": "gratification",
    "Année Universitaire": "annee",
    "Nom Etablissement d'accueil": "structure",
    "Etablissement d'Accueil - Commune": "ville",
    "Pays": "pays",
    "Service d'accueil - Pays": "pays_service",
}

SPECIALITES = {
    "Conventions Mat": "Matériaux",
    "Conventions IE": "Informatique et Électronique",
}


# Noms administratifs → noms usuels (ceux qu'un étudiant tape dans sa question)
NOMS_PAYS = {
    "CORÉE, RÉPUBLIQUE DE": "CORÉE DU SUD",
    "TCHÈQUE, RÉPUBLIQUE": "RÉPUBLIQUE TCHÈQUE",
    "TAÏWAN, PROVINCE DE LA REPUBLIQUE POPULAIRE DE CHINE": "TAÏWAN",
    "VIET NAM": "VIÊT NAM",
}


# Fonctions de traitement des données 
def clean(value) -> str:
    """Supprime tabulations, espaces multiples et valeurs vides."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


# Fonctions de conversion en chunks
def annee_etude(etape: str) -> str:
    """'4ème année Ingénieur ESIREM…' → '4A'."""
    m = re.match(r"\s*(\d)", etape)
    return f"{m.group(1)}A" if m else ""


# Fonctions de formatage des données
def format_gratification(raw: str) -> str:
    """La source ne précise ni la devise ni la périodicité : on reste prudent."""
    if not raw or "pas d" in raw.lower():
        return "non indemnisé"
    try:
        montant = float(raw.replace(",", "."))
    except ValueError:
        return raw
    if montant < 100:
        return f"{montant:g} (probablement un taux horaire, unité non précisée dans la source)"
    return f"{montant:g} (devise et périodicité non précisées dans la source)"


# Fonctions principales: load et conversion en chunks
def load(path: Path) -> pd.DataFrame:
    frames = []
    for sheet, df in pd.read_excel(path, sheet_name=None).items():
        df = df[list(KEEP)].rename(columns=KEEP)
        df = df.map(clean)
        df["specialite"] = SPECIALITES.get(sheet, sheet)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["niveau"] = df["etape"].map(annee_etude)
    df["pays"] = df["pays"].str.upper().replace(NOMS_PAYS)
    return df


def convention_chunks(df: pd.DataFrame) -> list[dict]:
    chunks = []
    for i, r in df.iterrows():
        text = (
            f"Stage à l'étranger réalisé en {r.annee} par un étudiant de {r.niveau} "
            f"(spécialité {r.specialite}, thématique {r.thematique.lower()}) "
            f"chez {r.structure}, à {r.ville.title()} ({r.pays.title()}). "
            f"Sujet : {r.sujet}. Gratification : {format_gratification(r.gratification)}."
        )
        chunks.append({
            "id": f"{SOURCE_ID}_{i:04d}",
            "text": text,
            "source_id": SOURCE_ID,
            "public": "sortant",
            "theme": "stage",
            "page": None,
            "url": None,
            "date": SOURCE_DATE,
            "pays": r.pays,
            "annee": r.annee,
            "niveau": r.niveau,
            "specialite": r.specialite,
        })
    return chunks


def pays_chunks(df: pd.DataFrame) -> list[dict]:
    chunks = []
    for pays, g in df.groupby("pays"):
        villes = ", ".join(v.title() for v, _ in Counter(g["ville"]).most_common(10))
        structures = ", ".join(s for s, _ in Counter(g["structure"]).most_common(10))
        specialites = ", ".join(f"{s} ({n})" for s, n in Counter(g["specialite"]).most_common())
        niveaux = ", ".join(f"{n} ({c})" for n, c in sorted(Counter(g["niveau"]).items()))
        non_indemnises = sum(format_gratification(x) == "non indemnisé" for x in g["gratification"])
        text = (
            f"Stages à l'étranger, pays : {pays.title()}. {len(g)} convention(s) entre "
            f"{min(g['annee'])} et {max(g['annee'])}. "
            f"Spécialités : {specialites}. Niveaux : {niveaux}. "
            f"Principales villes : {villes}. "
            f"Principales structures d'accueil : {structures}. "
            f"{non_indemnises} stage(s) sur {len(g)} non indemnisé(s)."
        )
        chunks.append({
            "id": f"{SOURCE_ID}_pays_{re.sub(r'[^A-Z]', '', pays)}",
            "text": text,
            "source_id": SOURCE_ID,
            "public": "sortant",
            "theme": "stage",
            "page": None,
            "url": None,
            "date": SOURCE_DATE,
            "pays": pays,
        })
    return chunks


def write_jsonl(path: Path, chunks: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

#cette fonction permet de vérifier les anomalies dans le dataframe, notamment les incohérences entre le pays et le pays de service, ainsi que les conventions avec le pays = FRANCE.
def report_anomalies(df: pd.DataFrame) -> None:
    diff = df[df["pays"] != df["pays_service"].str.upper()]
    if len(diff):
        print(f"  ⚠ {len(diff)} ligne(s) où 'Pays' ≠ 'Service d'accueil - Pays' :")
        for _, r in diff.iterrows():
            print(f"     {r.structure} ({r.ville}) : {r.pays} / {r.pays_service}")
    france = (df["pays"] == "FRANCE").sum()
    if france:
        print(f"  ⚠ {france} convention(s) avec pays = FRANCE (stage non international ?)")

# Fonctions principales: main
def main(path: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load(path)
    print(f"✓ {len(df)} conventions lues depuis {path.name}")
    report_anomalies(df)

    conv = convention_chunks(df)
    pays = pays_chunks(df)
    write_jsonl(OUT_DIR / "stages_conventions.jsonl", conv)
    write_jsonl(OUT_DIR / "stages_par_pays.jsonl", pays)
    print(f"✓ {len(conv)} chunks convention → {OUT_DIR / 'stages_conventions.jsonl'}")
    print(f"✓ {len(pays)} chunks pays       → {OUT_DIR / 'stages_par_pays.jsonl'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_XLSX)
