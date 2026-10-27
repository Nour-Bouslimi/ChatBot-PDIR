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

Installer [Ollama](https://ollama.com) (ou `winget install --id Ollama.Ollama -e --source winget --accept-source-agreements --accept-package-agreements`), puis :

```powershell
ollama pull bge-m3          # embeddings
ollama pull qwen3:8b        # LLM de réponse
ollama pull qwen2.5vl:7b    # vision : uniquement pour retranscrire les tableaux en image
```

## Régénérer les données

Les documents sources et les fichiers générés ne sont **pas dans git** (confidentialité, RGPD, taille).

### 1. Récupérer les fichiers partagés (OneDrive de l'équipe)

| Fichier | À placer dans |
|---|---|
| `Partenaires stages XS.xlsx` (données personnelles, ne jamais commiter) | `data/raw/private/` |
| `Forum International Version Finale.pdf`, `Présentation UQAC.pdf` | `data/raw/pdf/` |
| `forum-international-2026_p16.md` … `_p19.md` (tableaux vérifiés) | `data/processed/review/` |

⚠ Ne pas mettre `FAQ-ChatBot.pdf` dans `data/raw/pdf/` : c'est le jeu d'évaluation (`eval/questions.yaml`), pas une source.

### 2. Lancer le pipeline, dans cet ordre

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.ingestion.load_pdf                   # PDF locaux → data/processed/<nom>.json
& $py -m src.ingestion.load_stages_xlsx           # Excel anonymisé → data/processed/stages_*.jsonl
& $py -m src.ingestion.scrape_web                 # 55 sources en ligne → data/processed/<id>.json (~2 min)
& $py -m src.ingestion.extract_tables --verified  # tableaux vérifiés (review/*.md) → <id>_tables.json
& $py -m src.ingestion.chunker                    # tout → data/processed/chunks.jsonl
```

| Script | Rôle |
|---|---|
| `load_pdf` | Texte page par page ; signale les pages sans texte (images) |
| `load_stages_xlsx` | Supprime nom, prénom et mails ; corrige les anomalies ; 1 chunk par convention + 1 synthèse par pays |
| `scrape_web` | Texte principal des pages (sans menus) et PDF en ligne ; cache dans `data/raw/` ; `--force` pour retélécharger |
| `extract_tables` | Tableaux en image (`image_pages` dans `sources.yaml`) lus par un modèle de vision, **puis corrigés et vérifiés par l'équipe** avant indexation. Sans `--verified`, retranscrit les pages manquantes (voir [`eval/extraction_tableaux.md`](eval/extraction_tableaux.md)) |
| `chunker` | Nettoie (en-têtes répétés), découpe (800 car., chevauchement 150), ajoute les métadonnées et retire les doublons |

### Ajouter une source

1. Ajouter une entrée dans `data/sources.yaml` (`id`, `type`, `url` ou `file`, `public`, `theme`, `date`).
2. Relancer `scrape_web <id>` (source en ligne) ou `load_pdf` (PDF local), puis `chunker`.

## Organisation

Répartition des rôles, contrats entre modules et règles Git : voir [CONTRIBUTING.md](CONTRIBUTING.md).

```
data/        sources.yaml (58 sources), documents bruts (raw/) et extraits (processed/)
src/         ingestion/ · indexing/ · rag/ · api/ · ui/
eval/        questions.yaml (61 questions de la FAQ PDIR + hors périmètre), bilans d'évaluation
config.yaml  paramètres (modèle, chunking, recherche)
```
