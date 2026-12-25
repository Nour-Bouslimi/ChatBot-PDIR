# Assistant des Relations Internationales — Polytech Dijon

Chatbot conversationnel local (RAG) répondant aux questions des étudiants **entrants** (candidats internationaux) et **sortants** (stage ou semestre à l'étranger) du service des Relations Internationales (PDIR) de Polytech Dijon.

Le système s'appuie exclusivement sur les documents officiels du service (admission, visa, logement, bourses, universités partenaires...) et cite systématiquement ses sources, plutôt que de s'appuyer sur les connaissances générales d'un modèle de langage.

## Fonctionnalités

- **Réponses sourcées** : chaque réponse cite le document d'origine (citations cliquables).
- **Filtrage par public** : l'étudiant indique d'abord sa situation (entrant / sortant), ce qui restreint la recherche aux documents pertinents.
- **Multilingue** : le chatbot répond en anglais si la question est posée en anglais, en français sinon.
- **Refus maîtrisé** : une question hors périmètre déclenche un message explicatif plutôt qu'une réponse inventée.
- **100 % local** : aucun service cloud ni API payante — modèles exécutés via Ollama.
- **Streaming** : la réponse est affichée progressivement, token par token.

## Architecture

```
Ingestion → Chunking → Indexation → Recherche hybride → Génération → Interface
```

1. **Ingestion** : collecte des documents sources (PDF, pages web, fichiers Excel).
2. **Chunking** : découpage en passages de 800 caractères (chevauchement de 150).
3. **Indexation** : vectorisation des passages (embeddings) et stockage dans ChromaDB.
4. **Recherche hybride** : fusion RRF entre recherche vectorielle et recherche par mots-clés (BM25).
5. **Génération** : construction de la réponse par le LLM à partir des passages retrouvés.
6. **Interface** : affichage de la réponse à l'étudiant, avec citations et streaming.

## Stack technique

| Composant | Choix retenu |
|---|---|
| Langage | Python 3.11 |
| Exécution des modèles | Ollama (inférence locale) |
| Modèle de génération (LLM) | qwen3:8b |
| Modèle d'embeddings | bge-m3 (multilingue) |
| Lecture des tableaux en image | qwen2.5vl:7b |
| Base vectorielle | ChromaDB |
| Recherche par mots-clés | BM25 |
| API | FastAPI |
| Interface utilisateur | HTML / CSS / JavaScript (sans framework) |

## Installation

```bash
git clone https://github.com/Nour-Bouslimi/ChatBot-PDIR
cd ChatBot
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Installer [Ollama](https://ollama.com) puis récupérer les modèles nécessaires :

```bash
ollama pull qwen3:8b
ollama pull bge-m3
ollama pull qwen2.5vl:7b
```

## Configuration

Les paramètres du système (modèles, seuils, chemins) se règlent dans `config.yaml`.

## Utilisation

```bash
uvicorn src.api.main:app --reload
```

Ouvrir ensuite l'interface sur [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Captures d'écran

**Page d'accueil**

![Page d'accueil](screenshots/01-accueil.png)

**Choix de la situation de l'étudiant**

![Choix de la situation](screenshots/02-choix-situation.png)

**Parcours étudiant sortant (stage / semestre à l'étranger)**

![Parcours sortant](screenshots/03-flux-sortant.png)

**Parcours étudiant entrant (arrivée à Polytech Dijon)**

![Parcours entrant](screenshots/04-flux-entrant.png)

**Réponse en anglais**

![Réponse en anglais](screenshots/05-reponse-anglais.png)

## Structure du projet

```
ChatBot/
├── data/              # Documents sources et données traitées
├── eval/              # Jeux de questions et résultats d'évaluation
├── src/
│   ├── api/           # API FastAPI
│   ├── indexing/       # Indexation et recherche hybride
│   ├── ingestion/      # Collecte et préparation des documents
│   ├── rag/            # Génération des réponses
│   └── ui/             # Interface web
├── vectorstore/        # Base vectorielle ChromaDB
├── config.yaml         # Configuration du système
├── requirements.txt
├── CONTRIBUTING.md
└── README.md
```

## Évaluation

Le système est évalué sur un jeu de 61 questions réelles (`eval/questions.yaml`) et 24 questions volontairement hors périmètre (`eval/hors_perimetre.yaml`), pour mesurer à la fois la qualité de la recherche documentaire et la capacité du système à refuser une question hors sujet. Voir le dossier `eval/` pour le détail des résultats.

## Limites connues

- Temps de réponse élevé (100 à 250 secondes), lié au matériel disponible.
- Absence de mémoire conversationnelle : chaque question est traitée indépendamment.
- Couverture documentaire encore incomplète sur certains points.

## Équipe

Projet réalisé par Nour El Houda Bouslimi, Ahmad Itani et Meina El Khattat, dans le cadre du projet de 4e année à Polytech Dijon (tuteur : M. Sami Ferdjani).