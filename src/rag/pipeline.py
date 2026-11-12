"""Fonction finale du moteur RAG (contrat avec l'API et l'interface).

    answer(question, public=None) -> {"answer": str, "sources": [...], "found": bool, "type": str}

- sources : passages réellement cités par le LLM, [{"source_id", "page", "url", "excerpt"}]
- found   : True seulement pour une réponse tirée des documents
- type    : "answer"       réponse tirée des documents (found=True)
            "greeting"     politesse ou « qui es-tu ? », réponse immédiate sans LLM
            "out_of_scope" cas A : question hors sujet, ou aucun passage pertinent
            "not_found"    cas B : question dans le périmètre, mais absente des documents (+ contact RI)

Test en ligne de commande :
    python -m src.rag.pipeline "Quel est le montant de la bourse Erasmus+ ?"
    python -m src.rag.pipeline "Comment demander un logement Crous ?" --public entrant
    python -m src.rag.pipeline "Bonjour" --model llama3.2:3b     # autre modèle que config.yaml
"""
import re
import sys
from pathlib import Path

import yaml

from src.rag.llm import generate
from src.rag.prompts import (NOT_FOUND, OUT_OF_SCOPE, OUT_OF_SCOPE_TAG, SYSTEM_PROMPT, build_user_prompt,
                             not_found_message)
from src.rag.small_talk import small_talk

CONFIG = Path("config.yaml")
EXCERPT_LEN = 200

try:
    from src.rag.retriever import retrieve  # recherche hybride (Membre 2)
except ImportError:
    # En attendant le Membre 2 : recherche vectorielle seule, avec le seuil de config.yaml
    from src.indexing.vector_store import search_vector

    def retrieve(question: str, k: int | None = None, public: str | None = None) -> list[dict]:
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["retrieval"]
        hits = search_vector(question, k=k or cfg["top_k"], filters={"public": public})
        return [h for h in hits if h["score"] >= cfg["min_score"]]


def _cited_sources(answer: str, hits: list[dict]) -> list[dict]:
    """Passages cités dans la réponse ([1], [2]…), dans l'ordre des numéros ; tous si aucun n'est cité."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(hits)})
    chunks = [hits[n - 1]["chunk"] for n in cited] if cited else [h["chunk"] for h in hits]
    sources = {}
    for c in chunks:
        key = (c["source_id"], c.get("page"), c.get("url"))  # une seule entrée par document et par page
        sources.setdefault(key, {
            "source_id": c["source_id"],
            "page": c.get("page"),
            "url": c.get("url"),
            "excerpt": c["text"][:EXCERPT_LEN],
        })
    return list(sources.values())


def _without_sources(message: str, kind: str) -> dict:
    return {"answer": message, "sources": [], "found": False, "type": kind}


def answer(question: str, public: str | None = None, model: str | None = None) -> dict:
    reply = small_talk(question)
    if reply:
        return _without_sources(reply, "greeting")

    hits = retrieve(question, public=public)
    if not hits:
        # Rien de proche dans les documents : en pratique, surtout des questions hors sujet
        return _without_sources(OUT_OF_SCOPE, "out_of_scope")

    text = generate(SYSTEM_PROMPT, build_user_prompt(question, hits), model=model)
    if OUT_OF_SCOPE_TAG in text:
        return _without_sources(OUT_OF_SCOPE, "out_of_scope")
    if NOT_FOUND.rstrip(".") in text:
        return _without_sources(not_found_message(public), "not_found")
    return {"answer": text, "sources": _cited_sources(text, hits), "found": True, "type": "answer"}


if __name__ == "__main__":
    args = sys.argv[1:]
    public = args[args.index("--public") + 1] if "--public" in args else None
    model = args[args.index("--model") + 1] if "--model" in args else None
    question = next(a for a in args if not a.startswith("--") and a not in (public, model))

    result = answer(question, public=public, model=model)
    print(result["answer"])
    print(f"\nfound = {result['found']}  type = {result['type']}")
    for s in result["sources"]:
        where = f"p. {s['page']}" if s["page"] else (s["url"] or "")
        print(f"  - {s['source_id']} {where}")
