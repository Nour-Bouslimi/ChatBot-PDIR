# Travail en équipe (3 membres)

## Répartition par module

| Membre | Responsabilité | Dossiers |
|---|---|---|
| **A : Données** | Inventaire des sources, scraping web, extraction PDF, découpage en chunks | `data/`, `src/ingestion/` |
| **B : Moteur RAG** | Embeddings, index Chroma + BM25, recherche hybride, prompts, LLM | `src/indexing/`, `src/rag/` |
| **C : Produit & qualité** | API FastAPI, interface Streamlit, jeu d'évaluation, script d'éval | `src/api/`, `src/ui/`, `eval/` |

Le rapport et la présentation sont partagés : chacun rédige la partie de son module.

## Contrats entre modules (à ne pas changer sans prévenir l'équipe)

**1. Sortie de A → entrée de B** : `data/processed/chunks.jsonl`, un chunk par ligne :

```json
{"id": "reglement-etudes_p12_c3", "text": "…", "source_id": "reglement-etudes",
 "public": "sortant", "theme": "stage", "page": 12, "url": null, "date": "2026-09-01"}
```

**2. Sortie de B → entrée de C** : une fonction dans `src/rag/pipeline.py` :

```python
def answer(question: str, public: str | None = None) -> dict:
    # {"answer": str, "sources": [{"number", "source_id", "title", "page", "url", "excerpt"}], "found": bool}
```

Tant que le vrai module n'est pas prêt, chacun travaille avec une **version factice** :
B avec quelques chunks écrits à la main, C avec un `answer()` qui renvoie une réponse fixe.

## Git

- Une branche par tâche : `feat/pdf-loader`, `feat/retriever`, `feat/ui-chat`…
- Pull Request vers `main`, relue par un autre membre avant le merge.
- PR petites et fréquentes (au moins une par semaine et par membre).
- Ne jamais commiter `.venv/`, `vectorstore/`, `data/processed/` (régénérables) ni de clé API.

## Installation (chaque membre)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# + installer Ollama, puis : ollama pull bge-m3 ; ollama pull qwen3:8b
```
