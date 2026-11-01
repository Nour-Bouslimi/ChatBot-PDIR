"""Recherche hybride : mots-clés (BM25) + similarité (vecteurs).

    retrieve(question, k=5, public=None)          -> [{"chunk": {...}, "score": float}, ...]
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
- filters : ex. {"public": "sortant", "theme": "bourses", "pays": "ALLEMAGNE"}
  Pour "public", les chunks marqués "tous" sont toujours inclus (comme search_vector).

Test en ligne de commande :
    python -m src.rag.retriever "montant DYNASTAGE"                      # hybride
    python -m src.rag.retriever "Comment valider mon visa à l'OFII ?" --public entrant
    python -m src.rag.retriever "montant DYNASTAGE" --mode bm25          # bm25 | vector | hybrid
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


def search_hybrid(query: str, k: int = 10, filters: dict | None = None) -> list[dict]:
    if not query.strip():
        return []                       # sinon la recherche vectorielle renvoie des chunks au hasard
    w = _retrieval_config()["hybrid_weight"]
    vector_hits = search_vector(query, k=CANDIDATES, filters=filters)
    bm25_hits = search_bm25(query, k=CANDIDATES, filters=filters)
    return rrf_fuse([vector_hits, bm25_hits], [w, 1 - w], k)


def retrieve(question: str, k: int = 5, public: str | None = None) -> list[dict]:
    """Fonction utilisée par le pipeline (src/rag/pipeline.py) : les k meilleurs passages."""
    return search_hybrid(question, k=k, filters={"public": public})


SEARCHERS = {"hybrid": search_hybrid, "bm25": search_bm25, "vector": search_vector}


if __name__ == "__main__":
    args = sys.argv[1:]
    public = args[args.index("--public") + 1] if "--public" in args else None
    mode = args[args.index("--mode") + 1] if "--mode" in args else "hybrid"
    question = next(a for a in args if not a.startswith("--") and a not in (public, mode))

    print(f"Recherche {mode} | mots cherchés par BM25 :", tokenize(question))
    for i, hit in enumerate(SEARCHERS[mode](question, k=5, filters={"public": public}), start=1):
        c = hit["chunk"]
        where = f"p.{c['page']}" if c.get("page") else c.get("section") or ""
        print(f"{i}. [{hit['score']:.4f}] {c['source_id']} {where}")
        print("   " + c["text"].replace("\n", " ")[:200])
