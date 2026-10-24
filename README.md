# ChatBot-PDIR

Chatbot du service des Relations Internationales de Polytech Dijon (Université Bourgogne Europe).
Il répond aux questions des étudiants **entrants** (admission, Campus France, visa, logement, bourses)
et **sortants** (stages et semestres à l'étranger, Erasmus+, bourses Région BFC, assurance)
à partir des documents officiels uniquement (RAG), en citant ses sources.

## Stack

Python 3.11 · Ollama (LLM local + embeddings `bge-m3`) · ChromaDB + BM25 · FastAPI · Streamlit

## Démarrage

```powershell
git clone https://github.com/Nour-Bouslimi/ChatBot-PDIR.git
cd ChatBot-PDIR
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Installer [Ollama](https://ollama.com), puis :

```powershell
ollama pull bge-m3
ollama pull qwen3:8b
```

Extraire les PDF placés dans `data/raw/pdf/` :

```powershell
.\.venv\Scripts\python.exe -m src.ingestion.load_pdf
```

## Organisation

Répartition des rôles, contrats entre modules et règles Git : voir [CONTRIBUTING.md](CONTRIBUTING.md).

```
data/        sources.yaml, documents bruts (raw/) et extraits (processed/)
src/         ingestion/ · indexing/ · rag/ · api/ · ui/
eval/        jeu de questions et script d'évaluation
config.yaml  paramètres (modèle, chunking, recherche)
```
