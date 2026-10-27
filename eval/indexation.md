# Évaluation : indexation et recherche vectorielle

**Date :** 2026-10-27
**Scripts :** `src/indexing/build_index.py`, `src/indexing/vector_store.py`, test `eval/test_retrieval.py`
**Données :** 1 345 chunks (`data/processed/chunks.jsonl`, chunk_size 800, overlap 150)
**Embeddings :** `bge-m3` via Ollama (GPU GTX 1650, 100 % GPU), similarité cosinus, ChromaDB 1.5
**Temps d'indexation :** 851 s (~14 min, ~1,6 chunk/s)

## Protocole

- Questions : `eval/questions.yaml` = FAQ fournie par le PDIR. 20 questions ont une ou plusieurs sources attendues renseignées (`expected_source`), + 3 questions hors périmètre.
- Filtre `public` appliqué selon la question (entrant / sortant ; les chunks « tous » sont toujours inclus).
- Une réponse est correcte si un chunk d'une source attendue figure dans les 5 premiers résultats.

## Résultats — recherche vectorielle seule (k = 5)

| Métrique | Valeur |
|---|---|
| hit@1 (bonne source en 1re position) | **55 %** (11/20) |
| hit@5 (bonne source dans le top 5) | **95 %** (19/20) |
| MRR | **0,70** |

Détail par question : `eval/results/retrieval_vector_2026-10-27.json`.

Exemples réussis : bourse Erasmus+ stage Allemagne → tableau vérifié Forum p.19 (rang 1) ; logement Crous à Dijon (score 0,82) ; compte bancaire (0,82) ; validation du visa (rang 1).

### Échec : Q12 « Quelle est la date de début des cours ? »

Ce n'est **pas une erreur de recherche** : l'information n'est dans aucune source indexée. La page « Calendrier universitaire » de l'UBE ne contient que des intitulés de liens ; les dates sont dans des fichiers liés, dont la page **Polytech** `https://polytech.ube.fr/dates-de-rentree-3` (site Polytech Dijon découvert à cette occasion) → à ajouter aux sources.

## Questions hors périmètre et seuil de refus

| Question | Meilleur score |
|---|---|
| Menu du restaurant universitaire | 0,526 |
| Aide pour un devoir de mathématiques | 0,506 |
| Meilleure équipe de football | 0,404 |

- Score le plus **bas** d'une bonne réponse : **0,544** (Q34) — et 0,561 pour « montant DYNASTAGE » dans un test préliminaire.
- Score le plus **haut** hors périmètre : **0,526**.

Les deux plages se touchent : **un seuil sur le seul score vectoriel ne permet pas de détecter les questions hors périmètre de façon fiable** (`min_score: 0.3` de `config.yaml` ne bloquerait rien ; un seuil vers 0,53 rejetterait des questions légitimes). → À combiner avec BM25 (recherche hybride, aucun mot de « menu du restaurant » dans les sources) et avec la consigne de refus du LLM.

## Pistes

- Comparer chunk_size 500 / 800 (réindexation ~14 min par essai).
- Comparer avec la recherche hybride (vecteurs + BM25) : `python -m eval.test_retrieval --mode hybrid` une fois le retriever ajouté.
- Renseigner `expected_source` pour davantage de questions de la FAQ.
