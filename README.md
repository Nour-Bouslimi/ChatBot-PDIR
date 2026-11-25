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
| `Forum International Version Finale.pdf`, `Présentation UQAC.pdf`, `Reglement des études cycle ingenieur 2026 Polytech Dijon.pdf`, `Informations Polytech Green 26-27 - XS.pdf` | `data/raw/pdf/` |
| `forum-international-2026_p16.md` … `_p19.md`, `polytech-green-2026_p6.md` … `_p10.md`, `polytech-inscriptions_img1.md` … `_img3.md` (tableaux vérifiés) | `data/processed/review/` |

⚠ Ne pas mettre `FAQ-ChatBot.pdf` dans `data/raw/pdf/` : c'est le jeu d'évaluation (`eval/questions.yaml`), pas une source.

### 2. Lancer le pipeline, dans cet ordre

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.ingestion.load_pdf                   # PDF locaux → data/processed/<nom>.json
& $py -m src.ingestion.load_stages_xlsx           # Excel anonymisé → data/processed/stages_*.jsonl
& $py -m src.ingestion.load_calendar_xlsx         # calendrier annuel Polytech (Excel en ligne) → polytech_calendrier.jsonl
& $py -m src.ingestion.scrape_web                 # 77 sources en ligne → data/processed/<id>.json (~3 min)
& $py -m src.ingestion.extract_tables --verified  # tableaux vérifiés (review/*.md) → <id>_tables.json
& $py -m src.ingestion.chunker                    # tout → data/processed/chunks.jsonl (1 615 chunks attendus)
```

| Script | Rôle |
|---|---|
| `load_pdf` | Texte page par page ; signale les pages sans texte (images) |
| `load_stages_xlsx` | Supprime nom, prénom et mails ; corrige les anomalies ; 1 chunk par convention + 1 synthèse par pays |
| `load_calendar_xlsx` | Télécharge le calendrier 2026-2027 de Polytech Dijon ; 1 chunk rédigé par formation et par année (rentrée, semestres, vacances, départ en stage) |
| `scrape_web` | Texte principal des pages (sans menus) et PDF en ligne ; cache dans `data/raw/` ; `--force` pour retélécharger |
| `extract_tables` | Tableaux en image (`image_pages` dans `sources.yaml`) lus par un modèle de vision, **puis corrigés et vérifiés par l'équipe** avant indexation. Sans `--verified`, retranscrit les pages manquantes (voir [`eval/extraction_tableaux.md`](eval/extraction_tableaux.md)) |
| `chunker` | Nettoie (en-têtes répétés), découpe (800 car., chevauchement 150), ajoute les métadonnées et retire les doublons |

### Ajouter une source

1. Ajouter une entrée dans `data/sources.yaml` (`id`, `type`, `url` ou `file`, `public`, `theme`, `date`).
2. Relancer `scrape_web <id>` (source en ligne) ou `load_pdf` (PDF local), puis `chunker`.
3. Reconstruire l'index (section suivante).

## Construire l'index et évaluer la recherche

L'index vectoriel (`vectorstore/`) n'est **pas dans git** : chacun le construit à partir de `data/processed/chunks.jsonl`.
Il faut le reconstruire **à chaque modification des chunks** (nouvelle source, nouveau découpage).

```powershell
ollama pull bge-m3                                # une seule fois
& $py -m src.indexing.build_index                 # ~16 min (1 615 chunks, GPU) → vectorstore/
& $py -m eval.test_retrieval                      # évaluation sur la FAQ du PDIR
```

| Commande | Rôle |
|---|---|
| `build_index` | Calcule l'embedding de chaque chunk avec `bge-m3` (Ollama) et le stocke dans ChromaDB avec ses métadonnées (public, thème, page, url, pays…). Reconstruit l'index entier à chaque lancement |
| `vector_store` | Fournit `search_vector(query, k, filters)` → `[{"chunk", "score"}]` (score = similarité cosinus). Le filtre `public` inclut toujours les chunks « tous ». Test rapide : `& $py -m src.indexing.vector_store "ma question" --public entrant` |
| `eval.test_retrieval` | Vérifie que la recherche retrouve la source attendue pour les questions de `eval/questions.yaml` (hit@1, hit@5, MRR + scores hors périmètre). Options : `--k 10`, `--tag <nom>` (nomme l'essai, résultats dans `eval/results/`) |

Résultats actuels (recherche vectorielle seule, 26 questions) : hit@1 65 %, hit@5 96 %, MRR 0,77 — détails et analyse dans [`eval/indexation.md`](eval/indexation.md).

## Poser une question et lancer l'API

Prérequis : l'index est construit (section précédente) et Ollama tourne.

```powershell
& $py -m src.rag.pipeline "Quelle est la durée minimale du stage de 4e année ?" --public sortant
& $py -m src.rag.pipeline "Bonjour" --model llama3.2:3b   # --model : autre modèle que config.yaml
& $py -m uvicorn src.api.main:app --reload                # API → tester sur http://127.0.0.1:8000/docs
```

| Élément | Rôle |
|---|---|
| `answer(question, public)` (`src/rag/pipeline.py`) | Recherche + génération. Renvoie `{"answer", "sources", "found", "type"}` ; `public` : `entrant`, `sortant` ou vide (tous) |
| `type` | `answer` (réponse tirée des documents, sources citées) · `greeting` (bonjour, merci, « qui es-tu ? », réponse immédiate sans LLM) · `out_of_scope` (hors sujet) · `not_found` (dans le périmètre mais absent des documents, avec le contact RI) |
| `POST /ask` | Reçoit `{"question", "public"}`, appelle `answer()` et renvoie sa réponse. C'est ce qu'appelle l'interface |
| `GET /health` | Vérifie qu'Ollama répond, que les modèles (LLM + `bge-m3`) sont installés et que l'index existe (`503` sinon) |
| `eval.compare_models` | Compare plusieurs LLM sur les mêmes questions (qualité, temps). Options : `--models a,b`, `--tag <nom>` |

Sans carte graphique, une réponse prend 1 à 3 min avec `llama3.2:3b` et 1 à 9 min avec `qwen3:8b` (modèle de `config.yaml`) : l'interface doit afficher un indicateur de chargement.

## Organisation

Répartition des rôles, contrats entre modules et règles Git : voir [CONTRIBUTING.md](CONTRIBUTING.md).

```
data/        sources.yaml (83 sources), documents bruts (raw/) et extraits (processed/)
src/         ingestion/ · indexing/ · rag/ · api/ · ui/
eval/        questions.yaml (61 questions de la FAQ PDIR + hors périmètre), test_retrieval.py, bilans
vectorstore/ index ChromaDB (généré par build_index, hors git)
config.yaml  paramètres (modèle, chunking, recherche)
```
