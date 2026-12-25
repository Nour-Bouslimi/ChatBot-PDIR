"""API du chatbot, appelée par l'interface web.

    POST /ask         {"question", "public"} -> {"answer", "sources", "found", "type", "language"}   (appelle answer())
    POST /ask/stream  même requête, réponse au fur et à mesure (appelle answer_stream())
    GET  /health      Ollama répond, modèles présents, index construit
    GET  /            interface web (fichiers de src/ui/web/)

/ask/stream renvoie une ligne JSON par événement (NDJSON) :
    {"event": "token", "text": "..."}     morceau de texte à ajouter à l'affichage
    {"event": "done", "result": {...}}    fin : même contenu que /ask, qui remplace le texte affiché
    {"event": "error", "message": "..."}  fin : le chatbot n'a pas pu répondre (ex. Ollama arrêté)

Lancement :
    uvicorn src.api.main:app --reload
puis ouvrir http://127.0.0.1:8000 (interface) ou http://127.0.0.1:8000/docs (test des routes)
"""
import json
import logging
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.rag.pipeline import answer, answer_stream

CONFIG = Path("config.yaml")
WEB_DIR = Path("src/ui/web")
ERROR_MESSAGE = "Le chatbot est momentanément indisponible. Réessayez dans quelques instants."

log = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="ChatBot PDIR",
    description="Questions sur les Relations Internationales de Polytech Dijon (étudiants entrants et sortants).",
)


class Question(BaseModel):
    question: str = Field(min_length=1, examples=["Quelle est la durée minimale du stage de 4e année ?"])
    public: Literal["entrant", "sortant"] | None = Field(
        default=None, description="entrant = vient étudier à Dijon, sortant = part à l'étranger, vide = tous")


class Source(BaseModel):
    number: int | None = Field(description="numéro cité dans la réponse, vide si aucun document n'est cité")
    source_id: str
    title: str
    page: int | None = None
    url: str | None = None
    excerpt: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]
    found: bool
    type: Literal["answer", "greeting", "out_of_scope", "not_found"]
    language: Literal["fr", "en"] = Field(default="fr", description="langue de la question, et donc de la réponse")


@lru_cache(maxsize=1)
def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@app.post("/ask", response_model=Answer)
def ask(q: Question) -> dict:
    # `def` et non `async def` : answer() est lent (LLM), FastAPI le lance dans un thread à part
    return answer(q.question, public=q.public)


@app.post("/ask/stream")
def ask_stream(q: Question) -> StreamingResponse:
    def lines() -> Iterator[str]:
        try:
            for event in answer_stream(q.question, public=q.public):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception:
            # La réponse HTTP a déjà commencé (code 200) : l'erreur est envoyée comme un événement.
            # Le détail reste dans le terminal, l'étudiant voit un message simple.
            log.exception("Erreur pendant /ask/stream")
            yield json.dumps({"event": "error", "message": ERROR_MESSAGE}, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/health")
def health() -> JSONResponse:
    cfg = _config()
    checks = {"ollama": False, "models": {}, "index_chunks": 0}

    try:
        import ollama

        installed = {m.model for m in ollama.list().models}
        checks["ollama"] = True
        for name in (cfg["llm"]["model"], cfg["embeddings"]["model"]):
            # « bge-m3 » est installé sous le nom « bge-m3:latest »
            checks["models"][name] = name in installed or f"{name}:latest" in installed
    except Exception as e:  # Ollama arrêté ou injoignable
        checks["error"] = f"Ollama : {e}"

    try:
        from src.indexing.vector_store import _collection

        checks["index_chunks"] = _collection().count()
    except Exception as e:  # index pas encore construit (build_index)
        checks["error"] = f"Index : {e}"

    ok = checks["ollama"] and all(checks["models"].values()) and checks["index_chunks"] > 0
    return JSONResponse({"status": "ok" if ok else "error", **checks}, status_code=200 if ok else 503)


class WebFiles(StaticFiles):
    """Fichiers de l'interface, revérifiés à chaque chargement (Cache-Control: no-cache) : sans cela,
    le navigateur peut garder une ancienne version de chat.js ou style.css après une mise à jour."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# À la fin du fichier : « / » capte toutes les adresses qui ne sont pas une route ci-dessus
app.mount("/", WebFiles(directory=WEB_DIR, html=True), name="ui")
