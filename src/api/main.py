"""API du chatbot, appelée par l'interface Streamlit.

    POST /ask     {"question", "public"} -> {"answer", "sources", "found", "type"}   (appelle answer())
    GET  /health  Ollama répond, modèles présents, index construit

Lancement :
    uvicorn src.api.main:app --reload
puis tester dans la page générée automatiquement : http://127.0.0.1:8000/docs
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.rag.pipeline import answer

CONFIG = Path("config.yaml")

app = FastAPI(
    title="ChatBot PDIR",
    description="Questions sur les Relations Internationales de Polytech Dijon (étudiants entrants et sortants).",
)


class Question(BaseModel):
    question: str = Field(min_length=1, examples=["Quelle est la durée minimale du stage de 4e année ?"])
    public: Literal["entrant", "sortant"] | None = Field(
        default=None, description="entrant = vient étudier à Dijon, sortant = part à l'étranger, vide = tous")


class Source(BaseModel):
    source_id: str
    page: int | None = None
    url: str | None = None
    excerpt: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]
    found: bool
    type: Literal["answer", "greeting", "out_of_scope", "not_found"]


@lru_cache(maxsize=1)
def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@app.post("/ask", response_model=Answer)
def ask(q: Question) -> dict:
    # `def` et non `async def` : answer() est lent (LLM), FastAPI le lance dans un thread à part
    return answer(q.question, public=q.public)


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
