"""Fonction finale du moteur RAG (contrat avec l'API et l'interface).

    answer(question, public=None) -> {"answer": str, "sources": [...], "found": bool, "type": str}
    answer_stream(question, public=None) -> mêmes étapes, réponse au fur et à mesure (interface)

- sources : documents cités, [{"number", "source_id", "title", "page", "url", "excerpt"}]
            number = numéro affiché dans la réponse ([1], [2]…), dans l'ordre d'apparition ;
            None si le LLM n'a rien cité (la liste contient alors tous les documents consultés)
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
from collections.abc import Iterator
from pathlib import Path

import yaml

from src.rag.llm import generate_stream
from src.rag.prompts import (NOT_FOUND, OUT_OF_SCOPE, OUT_OF_SCOPE_TAG, SYSTEM_PROMPT, build_user_prompt,
                             not_found_message)
from src.rag.small_talk import small_talk

CONFIG = Path("config.yaml")
EXCERPT_LEN = 200
# Taille maximale des passages envoyés au LLM (caractères). Ollama coupe sans prévenir une requête de plus
# de 4096 tokens (~12 500 caractères, règles et réponse comprises), et un texte long ralentit la réponse.
MAX_PASSAGES = 6000
# Titres affichés pour les chunks qui n'en ont pas (Excel des stages, tableaux en image)
DEFAULT_TITLES = {
    "conventions-stages": "Stages à l'étranger des années précédentes",
    "polytech-inscriptions": "Inscriptions à Polytech Dijon",
}
# Abréviations des étudiants, expliquées avec les mots du calendrier (« 2e année du cycle ingénieur ») :
# sans cela, la recherche et le LLM prennent 4A pour une autre année
YEARS = {
    "1": "1re année du cycle préparatoire, PeiP 1",
    "2": "2e année du cycle préparatoire, PeiP 2",
    "3": "3e année, 1re année du cycle ingénieur",
    "4": "4e année, 2e année du cycle ingénieur",
    "5": "5e année, 3e année du cycle ingénieur",
}
# Questions sur les frais d'inscription : le tarif dépend de la nationalité, il faut les deux
FEES = re.compile(r"(?=.*\b(?:frais|tarif|co[uû]t|prix|pay|combien(?! de temps)))(?=.*\b(?:inscri|scolarit))", re.I | re.S)
FEES_HINT = "(tarif UE et frais différenciés hors UE)"
# Montant d'une bourse de mobilité, sans nommer un dispositif précis : consigne pour le LLM seulement.
# Sans elle, il donne le tarif Polytech Green à la place du forfait de l'UBE.
GRANTS = re.compile(r"(?=.*\b(?:montant|combien|quelle (?:bourse|aide)))(?=.*\b(?:bourse|aide|erasmus|touch))"
                    r"(?=.*\b(?:stage|semestre|[ée]tud|mobilit|an\b|ann[ée]e|[ée]change))"
                    r"(?!.*\b(?:green|r[ée]gion|aquisis|dynastage|forthem|ufa))", re.I | re.S)
GRANTS_HINT = (
    "\n(Donne d'abord la bourse de l'UBE : le forfait pour chacune des durées du passage, pour les étudiants boursiers Crous et non "
    "boursiers, sans et avec complément Inclusion. Recopie les montants du passage, sans faire de calcul. "
    "Polytech Green est une autre bourse : si un passage donne son montant par mois pour ce pays, indique-le à part.)"
)
# Une ou plusieurs citations à la suite : [1], [2][3], [1, 2]
CITATIONS = re.compile(r"\[\d+(?:, ?\d+)*\](?: ?\[\d+(?:, ?\d+)*\])*")
# Fin de texte qui peut encore devenir une citation ou la prolonger : « [ », « [1 », « [1] »
UNFINISHED_CITATION = re.compile(r"(?: ?\[[\d, ]*\]?)+ ?$")
HOLD_CHARS = len(NOT_FOUND) + 10   # au-delà, la réponse n'est plus un simple refus : on l'affiche

try:
    from src.rag.retriever import retrieve  # recherche hybride (Membre 2)
except ImportError:
    # En attendant le Membre 2 : recherche vectorielle seule, avec le seuil de config.yaml
    from src.indexing.vector_store import search_vector

    def retrieve(question: str, k: int | None = None, public: str | None = None) -> list[dict]:
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["retrieval"]
        hits = search_vector(question, k=k or cfg["top_k"], filters={"public": public})
        return [h for h in hits if h["score"] >= cfg["min_score"]]


def _clarify(question: str, public: str | None) -> str:
    """Précise la question pour la recherche et le LLM (l'étudiant ne voit pas cette version) :
    « rentrée de 4A » → « rentrée de 4A (4e année, 2e année du cycle ingénieur) »
    « frais d'inscription ? » → « frais d'inscription ? (tarif UE et frais différenciés hors UE) »"""
    question = re.sub(r"\b([1-5])[Aa]\b", lambda m: f"{m[0]} ({YEARS[m[1]]})", question)
    if public != "sortant" and FEES.match(question):
        question = f"{question} {FEES_HINT}"
    return question


def _instruct(question: str, public: str | None) -> str:
    """Question envoyée au LLM : pour un montant de bourse, précise quelles bourses distinguer."""
    return question + GRANTS_HINT if public != "entrant" and GRANTS.match(question) else question


def _fit(hits: list[dict]) -> list[dict]:
    """Garde les passages les mieux classés tant que le total tient dans MAX_PASSAGES."""
    kept, total = [], 0
    for hit in hits:
        size = len(hit["chunk"]["text"])
        if not kept or total + size <= MAX_PASSAGES:
            kept.append(hit)
            total += size
    return kept


def _source(chunk: dict, number: int | None) -> dict:
    return {
        "number": number,
        "source_id": chunk["source_id"],
        "title": chunk.get("title") or DEFAULT_TITLES.get(chunk["source_id"], chunk["source_id"]),
        "page": chunk.get("page"),
        "url": chunk.get("url"),
        "excerpt": chunk["text"][:EXCERPT_LEN],
    }


def _number_citations(text: str, hits: list[dict]) -> tuple[str, list[dict]]:
    """Renumérote les citations dans l'ordre où elles apparaissent : le LLM cite les numéros des passages
    ([4] puis [2]), l'étudiant voit [1] puis [2], qui correspondent à la liste des sources.
    Plusieurs passages d'un même document et d'une même page forment une seule source."""
    sources = {}

    def replace(match: re.Match) -> str:
        numbers = []
        for n in map(int, re.findall(r"\d+", match[0])):
            if 1 <= n <= len(hits):
                chunk = hits[n - 1]["chunk"]
                key = (chunk["source_id"], chunk.get("page"), chunk.get("url"))
                n = sources.setdefault(key, _source(chunk, len(sources) + 1))["number"]
            if n not in numbers:
                numbers.append(n)
        return "".join(f"[{n}]" for n in numbers)

    return CITATIONS.sub(replace, text), list(sources.values())


def _consulted_sources(hits: list[dict]) -> list[dict]:
    """Documents transmis au LLM quand il n'en cite aucun : number = None."""
    sources = {}
    for c in (h["chunk"] for h in hits):
        sources.setdefault((c["source_id"], c.get("page"), c.get("url")), _source(c, None))
    return list(sources.values())


def _without_sources(message: str, kind: str) -> dict:
    return {"answer": message, "sources": [], "found": False, "type": kind}


def _final(text: str, hits: list[dict], public: str | None) -> dict:
    if OUT_OF_SCOPE_TAG in text:
        return _without_sources(OUT_OF_SCOPE, "out_of_scope")
    if NOT_FOUND.rstrip(".") in text:
        return _without_sources(not_found_message(public), "not_found")
    text, sources = _number_citations(text, hits)
    return {"answer": text, "sources": sources or _consulted_sources(hits), "found": True, "type": "answer"}


def answer_stream(question: str, public: str | None = None, model: str | None = None) -> Iterator[dict]:
    """Même traitement que answer(), mais la réponse arrive au fur et à mesure (pour l'interface) :
        {"event": "token", "text": "..."}   morceau de texte à afficher à la suite des précédents
        {"event": "done", "result": {...}}  dernier événement : même dict que answer()
    Le texte final fait foi : si le LLM refuse (HORS_SUJET, NOT_FOUND), result["answer"] contient
    le message de refus, et l'interface doit remplacer ce qu'elle a affiché par ce texte."""
    reply = small_talk(question)
    if reply:
        yield {"event": "token", "text": reply}
        yield {"event": "done", "result": _without_sources(reply, "greeting")}
        return

    question = _clarify(question, public)
    hits = _fit(retrieve(question, public=public))
    if not hits:
        # Rien de proche dans les documents : en pratique, surtout des questions hors sujet
        yield {"event": "token", "text": OUT_OF_SCOPE}
        yield {"event": "done", "result": _without_sources(OUT_OF_SCOPE, "out_of_scope")}
        return

    # Le début de la réponse est retenu tant qu'il peut encore être un refus (HORS_SUJET ou NOT_FOUND,
    # éventuellement entre « ») : l'étudiant ne voit ainsi jamais ces codes internes.
    text, shown = "", 0
    for part in generate_stream(SYSTEM_PROMPT, build_user_prompt(_instruct(question, public), hits), model=model):
        text += part
        if len(text) < HOLD_CHARS or OUT_OF_SCOPE_TAG in text or NOT_FOUND.rstrip(".") in text:
            continue
        ready, _ = _number_citations(UNFINISHED_CITATION.sub("", text.lstrip()), hits)
        if len(ready) > shown:
            yield {"event": "token", "text": ready[shown:]}
            shown = len(ready)

    result = _final(text.strip(), hits, public)
    if shown == 0 or (result["found"] and len(result["answer"]) > shown):   # refus, ou fin retenue
        yield {"event": "token", "text": result["answer"][shown:]}
    yield {"event": "done", "result": result}


def answer(question: str, public: str | None = None, model: str | None = None) -> dict:
    return next(e["result"] for e in answer_stream(question, public, model) if e["event"] == "done")


if __name__ == "__main__":
    args = sys.argv[1:]
    public = args[args.index("--public") + 1] if "--public" in args else None
    model = args[args.index("--model") + 1] if "--model" in args else None
    question = next(a for a in args if not a.startswith("--") and a not in (public, model))

    # Affichage au fur et à mesure, comme dans l'interface
    streamed = ""
    for event in answer_stream(question, public=public, model=model):
        if event["event"] == "token":
            streamed += event["text"]
            print(event["text"], end="", flush=True)
    result = event["result"]
    if result["answer"] != streamed.strip():   # refus détecté à la fin : on affiche le message final
        print(f"\n\n{result['answer']}")
    print(f"\n\nfound = {result['found']}  type = {result['type']}")
    for s in result["sources"]:
        where = f"p. {s['page']}" if s["page"] else (s["url"] or "")
        number = f"[{s['number']}]" if s["number"] else "-"
        print(f"  {number} {s['title']} {where}")
