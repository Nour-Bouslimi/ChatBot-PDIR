"""Recherche hybride : mots-clés (BM25) + similarité (vecteurs).

    retrieve(question, k=5, public=None)          -> [{"chunk": {...}, "score": float}, ...] ou []
    search_hybrid(query, k=10, filters=None)      -> idem (fusion RRF des deux recherches)
    search_bm25(query, k=10, filters=None)        -> idem (mots-clés seuls)

Toutes ont la même sortie que search_vector (src/indexing/vector_store.py).

- search_bm25 : score BM25 (≥ 0, sans maximum fixe ; plus il est haut, plus la question et le chunk
  partagent de mots rares). Les chunks sans aucun mot en commun (score 0) ne sont pas renvoyés.
- search_hybrid : fusion RRF (Reciprocal Rank Fusion). Les scores des deux recherches ne sont pas
  comparables (cosinus 0-1 contre BM25 sans maximum) : on combine leurs RANGS,
      score = w / (60 + rang_vecteur) + (1 - w) / (60 + rang_bm25)
  avec w = retrieval.hybrid_weight de config.yaml (0,5 = poids égal). Un chunk absent d'une des
  deux listes ne reçoit que la part de l'autre : ceux trouvés par les deux passent devant.
  Les KEEP_VECTOR premiers résultats vectoriels sont toujours gardés : les grands tableaux (bourses)
  sont mal classés par BM25, et la fusion les faisait sortir des k résultats.
- filters : ex. {"public": "sortant", "theme": "bourses", "pays": "ALLEMAGNE"}
  Pour "public", les chunks marqués "tous" sont toujours inclus (comme search_vector).
- retrieve : recherche hybride + seuil de pertinence (MIN_VECTOR_SCORE) ; [] = rien de pertinent.

Test en ligne de commande :
    python -m src.rag.retriever "montant DYNASTAGE"                      # retrieve (avec seuil)
    python -m src.rag.retriever "Comment valider mon visa à l'OFII ?" --public entrant
    python -m src.rag.retriever "Qui a gagné la coupe du monde ?"        # → aucun passage pertinent
    python -m src.rag.retriever "montant DYNASTAGE" --mode bm25          # bm25 | vector | hybrid (sans seuil)
"""
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml
from rank_bm25 import BM25Okapi

from src.indexing.vector_store import search_vector

CONFIG = Path("config.yaml")
CHUNKS = Path("data/processed/chunks.jsonl")
RRF_K = 60          # constante usuelle du RRF : atténue l'écart entre le 1er rang et les suivants
CANDIDATES = 20     # résultats demandés à chaque recherche avant la fusion
KEEP_VECTOR = 3     # premiers résultats vectoriels toujours présents dans les k résultats
# Seuil de pertinence sur le MEILLEUR score vectoriel (cosinus) : en dessous, aucun passage
# n'est assez proche de la question → retrieve() renvoie [] (le pipeline répond found=False).
# Choisi sur les données : 61 questions de la FAQ ≥ 0,530 ; 22 questions hors sujet sur 24
# ≤ 0,510 (eval/hors_perimetre.yaml). Le score BM25 et le score RRF ne séparent pas les deux.
MIN_VECTOR_SCORE = 0.52

# Mots trop fréquents pour aider à trouver le bon passage (articles, pronoms, mots interrogatifs…).
# Écrits sans accents : ils sont comparés aux mots déjà normalisés par tokenize().
STOPWORDS = set("""
a au aux avec ce ces cet cette dans de des du elle elles en est et etre il ils je la le les leur
leurs lui ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses
son sont sur ta te tes toi ton tu un une vos votre vous y d l j m n s t c
ai as avons avez ont suis es etes sera seront peut peuvent puis dois doit faut faire fait
quel quelle quels quelles comment combien quand pourquoi si plus tres bien aussi
""".split())


def tokenize(text: str) -> list[str]:
    """Découpe un texte en mots comparables : minuscules, sans accents, sans mots vides.
    Un « s » final est retiré (bourses → bourse) pour que singulier et pluriel se correspondent."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))   # é → e
    words = re.findall(r"[a-z0-9]+", text)
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in words if w not in STOPWORDS]


@lru_cache(maxsize=1)
def _index() -> tuple[list[dict], BM25Okapi]:
    """Charge les chunks et construit l'index BM25 (une seule fois, ~1 s).
    Les champs vides sont omis, comme dans l'index vectoriel : les chunks sont identiques
    quelle que soit la recherche qui les renvoie."""
    with CHUNKS.open(encoding="utf-8") as f:
        chunks = [{k: v for k, v in json.loads(line).items() if v not in (None, "")} for line in f]
    return chunks, BM25Okapi([tokenize(c["text"]) for c in chunks])


def _match(chunk: dict, filters: dict | None) -> bool:
    """Mêmes règles que le `where` de search_vector."""
    for key, value in (filters or {}).items():
        if value is None:
            continue
        if key == "public":
            if chunk.get("public") not in (value, "tous"):
                return False
        elif chunk.get(key) != value:
            return False
    return True


def search_bm25(query: str, k: int = 10, filters: dict | None = None) -> list[dict]:
    chunks, bm25 = _index()
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(
        (i for i, c in enumerate(chunks) if scores[i] > 0 and _match(c, filters)),
        key=lambda i: scores[i], reverse=True,
    )
    return [{"chunk": chunks[i], "score": round(float(scores[i]), 4)} for i in ranked[:k]]


def rrf_fuse(rankings: list[list[dict]], weights: list[float], k: int) -> list[dict]:
    """Fusionne plusieurs listes classées : chaque chunk reçoit Σ poids / (RRF_K + rang)."""
    fused: dict[str, dict] = {}
    for hits, weight in zip(rankings, weights):
        for rank, hit in enumerate(hits, start=1):
            cid = hit["chunk"]["id"]
            entry = fused.setdefault(cid, {"chunk": hit["chunk"], "score": 0.0})
            entry["score"] += weight / (RRF_K + rank)
    ranked = sorted(fused.values(), key=lambda h: h["score"], reverse=True)[:k]
    return [{"chunk": h["chunk"], "score": round(h["score"], 6)} for h in ranked]


@lru_cache(maxsize=1)
def _retrieval_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["retrieval"]


def search_hybrid(query: str, k: int = 10, filters: dict | None = None,
                  min_score: float | None = None, weight: float | None = None) -> list[dict]:
    """min_score : si le meilleur score vectoriel est en dessous, renvoie [] (rien de pertinent).
    weight : poids des vecteurs dans la fusion (par défaut retrieval.hybrid_weight de config.yaml)."""
    if not query.strip():
        return []                       # sinon la recherche vectorielle renvoie des chunks au hasard
    w = _retrieval_config()["hybrid_weight"] if weight is None else weight
    vector_hits = search_vector(query, k=CANDIDATES, filters=filters)
    if min_score is not None and (not vector_hits or vector_hits[0]["score"] < min_score):
        return []
    bm25_hits = search_bm25(query, k=CANDIDATES, filters=filters)
    fused = rrf_fuse([vector_hits, bm25_hits], [w, 1 - w], 2 * CANDIDATES)
    if k <= KEEP_VECTOR:
        return fused[:k]
    # Les passages à garder prennent la place des moins bien classés parmi les autres
    keep = {h["chunk"]["id"] for h in vector_hits[:KEEP_VECTOR]}
    others = [h["chunk"]["id"] for h in fused if h["chunk"]["id"] not in keep]
    selected = keep | set(others[:k - len(keep)])
    return [h for h in fused if h["chunk"]["id"] in selected]


def retrieve(question: str, k: int = 5, public: str | None = None) -> list[dict]:
    """Fonction utilisée par le pipeline (src/rag/pipeline.py) : les k meilleurs passages,
    ou [] si aucun n'est assez pertinent (le pipeline répond alors found=False)."""
    return search_hybrid(question, k=k, filters={"public": public}, min_score=MIN_VECTOR_SCORE)


SEARCHERS = {"hybrid": search_hybrid, "bm25": search_bm25, "vector": search_vector}


if __name__ == "__main__":
    args = sys.argv[1:]
    public = args[args.index("--public") + 1] if "--public" in args else None
    mode = args[args.index("--mode") + 1] if "--mode" in args else "retrieve"
    question = next(a for a in args if not a.startswith("--") and a not in (public, mode))

    print(f"Recherche {mode} | mots cherchés par BM25 :", tokenize(question))
    if mode == "retrieve":
        best = search_vector(question, k=1, filters={"public": public})
        print(f"Meilleur score vectoriel : {best[0]['score']:.3f} (seuil {MIN_VECTOR_SCORE})")
        hits = retrieve(question, k=5, public=public)
        if not hits:
            print("→ Aucun passage pertinent : retrieve() renvoie [] (found = False)")
    else:
        hits = SEARCHERS[mode](question, k=5, filters={"public": public})
    for i, hit in enumerate(hits, start=1):
        c = hit["chunk"]
        where = f"p.{c['page']}" if c.get("page") else c.get("section") or ""
        print(f"{i}. [{hit['score']:.4f}] {c['source_id']} {where}")
        print("   " + c["text"].replace("\n", " ")[:200])
