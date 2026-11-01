# Évaluation : recherche hybride (BM25 + vecteurs) et seuil de pertinence

**Date :** 2026-11-01
**Module :** `src/rag/retriever.py`, fonction livrée au pipeline `retrieve(question, k=5, public=None)`
**Test :** `eval/test_retriever.py` (même fonction `evaluate()` et mêmes métriques que `eval/test_retrieval.py`)
**Données :** 1 475 chunks (`data/processed/chunks.jsonl`), index vectoriel `bge-m3` + ChromaDB (cf. `eval/indexation.md`)

## Méthode

| Étape | Choix |
|---|---|
| Recherche par mots-clés | BM25 (`rank-bm25`, BM25Okapi). Mots en minuscules, sans accents, sans mots vides français, « s » final retiré (bourses → bourse). Les chunks sans aucun mot en commun ne sont pas renvoyés. Mêmes filtres et même sortie que `search_vector` |
| Fusion | **RRF** (Reciprocal Rank Fusion) des 20 premiers résultats de chaque recherche : `score = w / (60 + rang_vecteur) + (1 − w) / (60 + rang_bm25)`, avec w = `hybrid_weight` = 0,5. On combine les **rangs** car les scores ne sont pas comparables (cosinus entre 0 et 1, BM25 sans maximum) |
| Seuil de pertinence | Si le **meilleur score vectoriel** est < **0,52**, `retrieve()` renvoie `[]` et le pipeline répond `found = False` |

## Protocole

- **Recherche :** 26 questions de la FAQ PDIR avec source attendue (`eval/questions.yaml`). Le filtre `public` est appliqué selon la question. Une réponse est correcte si un chunk d'une source attendue est dans les 5 premiers résultats.
- **Seuil :** les 61 questions de la FAQ, qui sont toutes dans le périmètre (elles doivent être acceptées), et 24 questions hors périmètre (`eval/hors_perimetre.yaml`, elles doivent être refusées). Ces 24 questions sont les 3 de `questions.yaml` et 21 ajoutées : culture générale, sport, programmation, mais aussi des questions proches du domaine (Dijon, restaurants, piscine).

## Résultats : comparaison des recherches (k = 5, 26 questions)

| Recherche | hit@1 | hit@5 | MRR | Absentes du top 5 |
|---|---|---|---|---|
| Vecteurs seuls (index Membre 1) | 65 % (17/26) | 96 % | 0,77 | Q12 |
| BM25 seul | 65 % (17/26) | 92 % | 0,76 | Q12, Q38 |
| **Hybride RRF (w = 0,5)** | **81 % (21/26)** | **96 %** | **0,87** | Q12 |

- **hit@5 ne bouge pas (96 %)** : la seule question ratée, Q12 (date de rentrée), n'a pas de réponse dans les sources indexées (cf. `eval/indexation.md`). Aucune recherche ne peut la trouver.
- **Le classement s'améliore nettement** : hit@1 passe de 65 % à 81 % et le MRR de 0,77 à 0,87. Le bon passage arrive plus souvent en tête, ce qui compte pour le LLM et permet de lui passer moins de passages.
- **Rangs modifiés** (vecteurs → hybride) : Q3 3→1, Q30 4→1, Q43 2→1, Q45 2→1, Q46 5→1. Une seule régression : Q6 1→2.
- **Les deux recherches se complètent.** Q38 (« Dans quels pays puis-je effectuer mon stage ? ») est trop générale pour BM25 : ses mots (stage, mobilité) sont partout. Les vecteurs la trouvent, et la fusion la garde au rang 3. À l'inverse, BM25 fait remonter les passages qui contiennent les mots exacts de la question : sigles, noms de dispositifs (DYNASTAGE, OFII), noms de pays.

### Poids de la fusion (part des vecteurs)

| w | hit@1 | hit@5 | MRR |
|---|---|---|---|
| 0,3 | 85 % | 96 % | 0,88 |
| **0,5 (retenu)** | 81 % | 96 % | 0,87 |
| 0,7 | 73 % | 96 % | 0,83 |

Donner plus de poids à BM25 aide légèrement. Mais l'écart entre 0,3 et 0,5 ne tient qu'à **une seule question** sur 26 : ce n'est pas significatif, d'où le choix du poids neutre 0,5. Il faudrait plus de questions avec source attendue pour trancher.

### Temps de réponse

| Recherche | Temps par question |
|---|---|
| Vecteurs | ~195 ms (calcul de l'embedding de la question par `bge-m3`) |
| BM25 | ~4 ms (index en mémoire, construit en 0,45 s au premier appel) |
| Hybride | ~215 ms |

BM25 ne coûte presque rien : la recherche hybride est à peine plus lente que la recherche vectorielle.

## Résultats : seuil de pertinence

**Choix du signal.** Plusieurs signaux ont été comparés sur les 61 + 24 questions :

| Signal | Questions FAQ | Hors sujet | Sépare les deux ? |
|---|---|---|---|
| **Meilleur score vectoriel** | min 0,530 | 22/24 ≤ 0,510 | ✅ presque |
| Meilleur score BM25 | min 6,6 | max 18,5 | ❌ |
| Score RRF du 1er résultat | min 0,0082 | max 0,0164 | ❌ |
| Accord vecteurs / BM25 (chunks communs dans les 20 premiers) | 0 à 14 | 0 à 11 | ❌ |

BM25 ne repère pas les questions hors sujet : leurs mots existent souvent dans les sources. « Restaurant universitaire » apparaît dans la page sur la carte étudiante, et « changer mot de passe compte » dans la FAQ d'accès à MesServices.etudiant.gouv.fr (score BM25 18,5, plus haut que la plupart des vraies questions). Le seuil porte donc sur le score vectoriel, fixé à **0,52**, entre 0,510 et 0,530.

| Mesure | Résultat |
|---|---|
| Questions FAQ acceptées | **61/61** (aucune vraie question refusée) |
| Questions hors sujet refusées | **22/24** |

Questions hors sujet acceptées :

| Question | Meilleur score vectoriel |
|---|---|
| Comment changer le mot de passe de mon compte Instagram ? | 0,554 |
| Quel est le meilleur restaurant de pizza à Dijon ? | 0,547 |

Ces deux questions sont plus proches des sources que certaines vraies questions, comme Q39 (0,530) ou Q34 (0,547). Aucun seuil ne peut donc les refuser sans refuser aussi des questions légitimes. Elles sont laissées à la **deuxième sécurité** : le prompt système (Membre 3) demande au LLM de répondre « Je ne trouve pas cette information… » quand les passages ne contiennent pas la réponse.

## Limites

- **Marge faible :** 0,52 pour le seuil contre 0,530 pour la vraie question la plus basse. Une nouvelle question légitime mal formulée pourrait être refusée.
- **Seuil choisi et vérifié sur les mêmes questions :** les chiffres sont donc optimistes. Il faudra le revérifier avec de nouvelles questions, de vrais étudiants par exemple.
- **Le seuil dépend de l'index :** il faudra le remesurer si on change de modèle d'embedding ou de taille de chunk (comparaison 500 / 800 de Membre 1).
- Seulement 26 questions ont une source attendue : une question représente environ 4 points de hit@1.
- `config.yaml` contient `min_score: 0.3`. Cette valeur ne bloquerait aucune question ; la valeur mesurée est 0,52. **À décider en équipe**, puisque la version de secours du pipeline utilise ce paramètre.

## Reproduire

```powershell
& $py -m eval.test_retriever                 # ~2 min 30 → eval/results/retriever_<date>.json
& $py -m src.rag.retriever "ma question" --public sortant          # retrieve() avec seuil
& $py -m src.rag.retriever "ma question" --mode bm25               # bm25 | vector | hybrid
```

Détail par question : `eval/results/retriever_2026-11-01.json`.
