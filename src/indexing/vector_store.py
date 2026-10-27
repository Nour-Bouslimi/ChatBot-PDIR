"""Recherche par similarité dans l'index vectoriel (contrat avec le module retriever).

    search_vector(query, k=10, filters=None) -> [{"chunk": {...}, "score": float}, ...]

- score : similarité cosinus entre la question et le chunk (1 = identique, 0 = sans rapport)
- filters : ex. {"public": "sortant", "theme": "bourses", "pays": "ALLEMAGNE"}
  Pour "public", les chunks marqués "tous" sont toujours inclus.

Test en ligne de commande :
    python -m src.indexing.vector_store "Quel est le montant de la bourse Erasmus+ stage en Allemagne ?"
    python -m src.indexing.vector_store "Comment demander un logement Crous ?" --public entrant
"""
import sys
from functools import lru_cache
from pathlib import Path

import chromadb
import ollama
import yaml

CONFIG = Path("config.yaml")
COLLECTION = "pdir"


@lru_cache(maxsize=1)
def _collection():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=cfg["paths"]["vectorstore"])
    return client.get_collection(COLLECTION)


def _where(filters: dict | None) -> dict | None:
    """Traduit les filtres en clause `where` de Chroma."""
    if not filters:
        return None
    clauses = []
    for key, value in filters.items():
        if value is None:
            continue
        if key == "public":
            clauses.append({"public": {"$in": [value, "tous"]}})
        else:
            clauses.append({key: value})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def search_vector(query: str, k: int = 10, filters: dict | None = None) -> list[dict]:
    collection = _collection()
    model = collection.metadata["embedding_model"]   # le même modèle qu'à l'indexation
    query_embedding = ollama.embed(model=model, input=[query])["embeddings"][0]

    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=_where(filters),
    )
    return [
        {"chunk": {"id": cid, "text": doc, **meta}, "score": round(1 - dist, 4)}
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


if __name__ == "__main__":
    args = sys.argv[1:]
    public = args[args.index("--public") + 1] if "--public" in args else None
    question = next(a for a in args if not a.startswith("--") and a != public)

    for i, hit in enumerate(search_vector(question, k=5, filters={"public": public}), start=1):
        c = hit["chunk"]
        where = f"p.{c['page']}" if c.get("page") else c.get("section", "")
        print(f"{i}. [{hit['score']:.3f}] {c['source_id']} {where}")
        print("   " + c["text"].replace("\n", " ")[:200])
