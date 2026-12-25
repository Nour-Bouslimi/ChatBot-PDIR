"""Rassemble toutes les sources extraites en un seul fichier de chunks pour l'indexation.

Entrées (data/processed/) :
  - <id>.json                  pages web et PDF téléchargés (scrape_web.py)
  - <nom du fichier>.json      PDF locaux (load_pdf.py), reliés à leur source via `file`
  - <id>_tables.json           tableaux en image (extract_tables.py) : seules les pages verified=true
  - fichiers `outputs` (xlsx)  déjà découpés : conventions de stage (load_stages_xlsx.py),
                               calendrier annuel (load_calendar_xlsx.py)

Sortie : data/processed/chunks.jsonl, au format du contrat (voir CONTRIBUTING.md) :
  {"id", "text", "source_id", "public", "theme", "page", "url", "date", + "title", "section"}

Usage :
    python -m src.ingestion.chunker
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import yaml

SOURCES = Path("data/sources.yaml")
CONFIG = Path("config.yaml")
PROC = Path("data/processed")
OUT = PROC / "chunks.jsonl"

MIN_CHARS = 100         # une page/section plus courte (titre seul, slide image…) est ignorée
GENERIC_HEADINGS = {"contact", "contacts"}   # titres d'encadrés : ne décrivent pas le contenu qui suit
WIDE_TABLE = 6          # à partir de 6 colonnes, un tableau est réécrit en phrases (voir wide_table_texts)
REPEAT_RATIO = 0.4      # une ligne présente sur ≥ 40 % des pages d'un PDF = en-tête/pied de page


# ----------------------------------------------------------------- nettoyage

def clean_text(text: str) -> str:
    text = text.replace(" ", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def join_broken_lines(text: str) -> str:
    """Recolle les phrases coupées par la mise en page d'un PDF (« la durée↵minimale de stage »).
    Une ligne est recollée à la suivante si elle ne finit pas par une ponctuation et que la
    suivante commence par une minuscule : les titres et les puces restent sur leur ligne."""
    return re.sub(r"(?<=[^\s.:;!?…])[ \t]*\n[ \t]*(?=[a-zàâçéèêëîïôûùüÿœæ(])", " ", text)


def remove_repeated_lines(pages: list[dict]) -> list[dict]:
    """Retire les en-têtes/pieds de page répétés (ex. « Forum International · Polytech Dijon »)
    et les numéros de page seuls sur leur ligne (« 5 » ou « 5/27 »)."""
    if len(pages) < 5:
        return pages
    counts = Counter(
        line.strip() for p in pages for line in set(p["text"].splitlines()) if line.strip()
    )
    repeated = {line for line, n in counts.items() if n >= REPEAT_RATIO * len(pages)}
    for p in pages:
        lines = [
            l for l in p["text"].splitlines()
            if l.strip() not in repeated and not re.fullmatch(r"\s*\d{1,3}(\s*/\s*\d{1,3})?\s*", l)
        ]
        p["text"] = "\n".join(lines)
    return pages


# ----------------------------------------------------------------- découpage

SEPARATORS = ["\n\n", "\n", ". ", " "]

#cette fonction permet de découper un texte en morceaux d'une taille maximale donnée, avec un chevauchement entre les morceaux. Elle essaie de couper le texte de préférence entre paragraphes, puis entre lignes, puis entre phrases. Chaque morceau reprend la fin du précédent (overlap).
def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Découpe en morceaux de ~size caractères, en coupant de préférence entre paragraphes,
    puis entre lignes, puis entre phrases. Chaque morceau reprend la fin du précédent (overlap)."""
    if len(text) <= size:
        return [text]

    pieces = [text]
    for sep in SEPARATORS:
        if all(len(p) <= size for p in pieces):
            break
        pieces = [part for p in pieces for part in (_split_keep(p, sep) if len(p) > size else [p])]

    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) > size:
            chunks.append(current.strip())
            tail = current[-overlap:]
            # le chevauchement commence en début de mot
            current = tail[tail.find(" ") + 1:] if " " in tail else tail
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks

#cette fonction permet de découper un texte en morceaux d'une taille maximale donnée, avec un chevauchement entre les morceaux. Elle essaie de couper le texte de préférence entre paragraphes, puis entre lignes, puis entre phrases. Chaque morceau reprend la fin du précédent (overlap).
def _split_keep(text: str, sep: str) -> list[str]:
    """Comme str.split mais garde le séparateur à la fin de chaque morceau."""
    parts = text.split(sep)
    return [p + sep for p in parts[:-1]] + [parts[-1]]

#cette fonction permet de générer un identifiant unique pour chaque chunk en utilisant le hachage MD5 du texte du chunk. Cela permet d'éviter les doublons et de faciliter la gestion des chunks.
def section_label(path: list[str]) -> str:
    """Chemin des titres, coupé au premier titre générique (« Contact »…) : sur certains sites,
    le contenu qui suit ces encadrés n'a pas de titre propre et en hériterait à tort."""
    kept = []
    for title in path:
        if title.lower() in GENERIC_HEADINGS:
            break
        kept.append(title)
    return " > ".join(kept)

#cette fonction permet de découper un texte Markdown en sections basées sur les titres. Elle retourne une liste de tuples contenant le chemin des titres et le contenu correspondant à chaque section. Cela permet de structurer le texte pour une meilleure organisation et compréhension.
def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Découpe un texte Markdown par titres. Retourne (chemin des titres, contenu)."""
    sections, path, buf = [], [], []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if buf:
                sections.append((section_label(path), "\n".join(buf)))
                buf = []
            level, title = len(m.group(1)), m.group(2).strip(" *")
            path = path[: level - 1] + [title]
        else:
            buf.append(line)
    if buf:
        sections.append((section_label(path), "\n".join(buf)))
    return sections


# ----------------------------------------------------------------- construction des chunks

def make_chunk(src: dict, text: str, chunk_id: str, page, title: str, section: str) -> dict:
    # Le titre et la section sont ajoutés au texte : ils donnent du contexte à l'embedding
    header = " — ".join(x for x in (title, section) if x)
    return {
        "id": chunk_id,
        "text": f"{header}\n{text}" if header else text,
        "source_id": src["id"],
        "public": src["public"],
        "theme": src["theme"],
        "page": page,
        "url": src.get("url"),
        "date": str(src["date"]),
        "title": title,
        "section": section,
    }

#cette fonction chunks from pages permet de découper un document PDF en plusieurs chunks, en conservant le numéro de page pour les citations. Elle retourne une liste de dictionnaires représentant les chunks extraits du document.
def chunks_from_pages(src: dict, data: dict, size: int, overlap: int, skip_pages=()) -> list[dict]:
    """PDF : un ou plusieurs chunks par page (le numéro de page sert aux citations)."""
    title = src.get("title") or data.get("title") or Path(data.get("file", src["id"])).stem
    pages = remove_repeated_lines([dict(p) for p in data["pages"]])
    chunks = []
    for p in pages:
        if p["page"] in skip_pages:
            continue
        text = join_broken_lines(clean_text(p["text"]))
        if len(text) < MIN_CHARS:
            continue
        for i, part in enumerate(split_text(text, size, overlap)):
            chunks.append(make_chunk(src, part, f"{src['id']}_p{p['page']}_c{i}", p["page"], title, ""))
    return chunks

#cette fonction chunks from web permet de découper une page web en plusieurs chunks, en utilisant les titres pour structurer le texte. Elle retourne une liste de dictionnaires représentant les chunks extraits de la page web.
def chunks_from_web(src: dict, data: dict, size: int, overlap: int) -> list[dict]:
    """Page web (Markdown) : découpage par section (titres), puis par taille."""
    title = data.get("title", "")
    chunks = []
    for s, (section, body) in enumerate(split_markdown_sections(data["pages"][0]["text"])):
        body = clean_text(body)
        if len(body) < MIN_CHARS:
            continue
        for i, part in enumerate(split_text(body, size, overlap)):
            chunks.append(make_chunk(src, part, f"{src['id']}_s{s}_c{i}", None, title, section))
    return chunks

def wide_table_texts(text: str, note: str = "", examples: dict | None = None) -> list[str]:
    """Réécrit un tableau large (≥ WIDE_TABLE colonnes) en phrases, un texte par valeur de la 1re colonne
    (ex. un par groupe de pays) : dans un tableau de 8 colonnes, le LLM se trompe de ligne ou de colonne.
    Une ligne par montant, avec son intitulé complet : avec plusieurs montants sur une ligne, le LLM
    en oubliait ou les mélangeait.
        - Étudiant non boursier Crous, sans complément Inclusion : 1 350 €
        - Étudiant non boursier Crous, avec complément Inclusion : 2 100 €
    note, examples : `table_notes` et `group_examples` de sources.yaml (mots employés par les étudiants).
    Retourne [text] si le tableau n'est pas large."""
    lines = [l for l in text.splitlines() if l.strip()]
    table = [l for l in lines if l.startswith("|")]
    rows = [[cell.strip() for cell in l.strip("|").split("|")] for l in table]
    if not rows or len(rows[0]) < WIDE_TABLE:
        return [text]

    def plain(s: str) -> str:
        return s.replace("\\*", "").replace("*", "").strip()

    title = plain(lines[0]).lstrip("# ")
    definitions = [plain(l).lstrip("- ") for l in lines if l.startswith("- ")]   # « Groupe 1 : Allemagne… »
    footnotes = [plain(l) for l in lines[lines.index(table[-1]) + 1:]]
    header, body = [plain(h) for h in rows[0]], rows[2:]                         # rows[1] = |---|---|

    texts = []
    for group in dict.fromkeys(r[0] for r in body):
        name = group.split(" + ")[0].split(" (")[0]
        countries = next((d for d in definitions if name in d), group).rstrip(".")
        if name in (examples or {}):
            countries += f", par exemple : {examples[name]}"
        out = [l for l in (note, title, f"Pays : {countries}.") if l]
        for row in (r for r in body if r[0] == group):
            out.append(f"\n{row[1]} :")
            for h, value in zip(header[2:], row[2:]):
                profile, _, detail = h.partition(" – ")   # « Étudiant boursier Crous – Avec complément » → profil, précision
                detail = detail.replace(" – ", ", ")
                label = f"{profile}, {detail[:1].lower()}{detail[1:]}" if detail else profile
                out.append(f"- {label} : {value.strip()}")
        texts.append("\n".join(out + [""] + footnotes))
    return texts


#cette fonction chunks from tables permet de découper les pages de tableaux vérifiés (erasmus+) en chunks, en conservant le numéro de page pour les citations. Elle retourne une liste de dictionnaires représentant les chunks extraits des tableaux.
def chunks_from_tables(src: dict, data: dict) -> list[dict]:
    """Tableaux vérifiés : un chunk par page, jamais coupé (un tableau coupé perd ses en-têtes),
    sauf les tableaux larges : un chunk par groupe de lignes, réécrit en phrases.
    Image d'une page web : pas de numéro de page (la citation renvoie à l'URL)."""
    chunks = []
    is_pdf = src["type"] == "pdf"
    for p in data["pages"]:
        if not p.get("verified"):
            print(f"  ⚠ {src['id']} p{p['page']} non vérifiée : ignorée")
            continue
        text = clean_text(p["text"])
        chunk_id = f"{src['id']}_{'p' if is_pdf else 'img'}{p['page']}_table"
        parts = wide_table_texts(text, src.get("table_notes", {}).get(p["page"], ""), src.get("group_examples"))
        for n, part in enumerate(parts, start=1):
            part_id = chunk_id if len(parts) == 1 else f"{chunk_id}_{n}"
            chunks.append(make_chunk(src, part, part_id, p["page"] if is_pdf else None, src.get("title", ""), ""))
    return chunks

#cette fonction load json permet de charger un fichier JSON à partir d'un chemin donné. Si le fichier existe, il est lu et converti en dictionnaire Python. Sinon, la fonction retourne None.
# Cela permet de gérer les fichiers JSON de manière flexible dans le processus d'ingestion des données.
def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

# cette fonction main est le point d'entrée du script. Elle lit la configuration et les sources, puis parcourt chaque source pour générer des chunks à partir des pages web, des PDF et des tableaux.
# Les chunks sont ensuite sauvegardés dans un fichier JSONL unique, avec un bilan des résultats affiché à la fin.
def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["chunking"]
    size, overlap = cfg["chunk_size"], cfg["chunk_overlap"]
    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]

    all_chunks, missing = [], []
    for src in sources:
        if src["type"] == "xlsx":
            # Déjà découpé par load_stages_xlsx.py / load_calendar_xlsx.py (fichiers listés dans `outputs`)
            for name in src["outputs"]:
                path = PROC / name
                if path.exists():
                    all_chunks += [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
                else:
                    missing.append(f"{src['id']} ({name})")
            continue

        # PDF local : fichier nommé d'après le PDF ; sinon (web, PDF téléchargé) : d'après l'id
        if src.get("file"):
            data = load_json(PROC / f"{Path(src['file']).stem}.json")
        else:
            data = load_json(PROC / f"{src['id']}.json")
        if data is None:
            missing.append(src["id"])
            continue

        tables = load_json(PROC / f"{src['id']}_tables.json")
        if tables:
            # Les pages tableaux sont remplacées par leur transcription vérifiée
            verified = {p["page"] for p in tables["pages"] if p.get("verified")}
            all_chunks += chunks_from_tables(src, tables)
        else:
            verified = set()

        if data["type"] == "web":
            all_chunks += chunks_from_web(src, data, size, overlap)
        else:
            all_chunks += chunks_from_pages(src, data, size, overlap, skip_pages=verified)

    # Doublons exacts (ex. même encadré sur plusieurs pages d'un site)
    seen, unique = set(), []
    for c in all_chunks:
        h = hashlib.md5(c["text"].split("\n", 1)[-1].encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(c)

    with OUT.open("w", encoding="utf-8") as f:
        for c in unique:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------- bilan
    lengths = [len(c["text"]) for c in unique]
    print(f"✓ {len(unique)} chunks → {OUT}  ({len(all_chunks) - len(unique)} doublons retirés)")
    print(f"  longueur : moyenne {sum(lengths) // len(lengths)} car., max {max(lengths)} car.")
    print("  par public :", dict(Counter(c["public"] for c in unique)))
    print("  par thème  :", dict(Counter(c["theme"] for c in unique).most_common()))
    per_source = Counter(c["source_id"] for c in unique)
    empty = [s["id"] for s in sources if s["id"] not in per_source and s["id"] not in missing]
    if empty:
        print("  ⚠ sources sans aucun chunk :", ", ".join(empty))
    if missing:
        print("  ✗ sources non extraites (lancer load_pdf / scrape_web / load_stages_xlsx / load_calendar_xlsx) :",
              ", ".join(missing))


if __name__ == "__main__":
    main()
