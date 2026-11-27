# Évaluation : réponses du chatbot de bout en bout

**Date :** 2026-11-28
**Module évalué :** `answer(question, public=None)` (`src/rag/pipeline.py`) : `retrieve()` (recherche hybride + seuil) → prompt → LLM
**Test :** `eval/test_answers.py`
**Modèle :** `qwen3:8b` (Ollama, CPU), embeddings `bge-m3`, seuil de `retrieve()` = 0,52

## Ce qu'on vérifie

Pour chaque question, on regarde la réponse complète du chatbot, pas seulement les passages retrouvés :

1. **Questions FAQ** (dans le périmètre) : la réponse est-elle juste par rapport à la FAQ PDIR et aux sources ? La bonne source est-elle citée ? Le chatbot invente-t-il des informations ?
2. **Questions hors sujet** : le chatbot refuse-t-il bien de répondre ?

## Protocole

| | |
|---|---|
| Questions FAQ | Les **28** questions de `eval/questions.yaml` qui ont une source attendue (26 au 1er passage : Q14 et Q15 n'avaient pas de source avant les données de Nour) |
| Questions hors sujet | Les **24** questions de `eval/hors_perimetre.yaml` |
| Vérifications automatiques | Type de réponse (`answer`, `out_of_scope`, `not_found`), source citée ∈ sources attendues, présence de citations `[n]`, refus par le seuil ou par le LLM |
| Notation manuelle | Grille Excel générée par `--grille` : chaque réponse FAQ est comparée aux extraits cités et à la réponse PDIR attendue, puis notée (voir ci-dessous) |

**Notes utilisées :**

| Note | Définition |
|---|---|
| correcte | répond à la question ; les informations sont justes |
| partielle | juste mais incomplète, trop vague, ou mélangée à une information hors sujet |
| fausse | contient une information erronée (montant, date, durée, démarche…) |
| refus à tort | le chatbot refuse alors que la question est dans le périmètre |
| inventé (oui/non) | la réponse contient une information absente des passages cités |

**Commandes :**

```bash
python -m eval.test_answers --tag <nom>                    # pose les questions (reprend là où il s'est arrêté)
python -m eval.test_answers --tag <nom> --bilan --grille   # bilan + grille Excel à noter
```

Les réponses (`eval/results/answers_*.jsonl`) et les grilles (`grille_*.xlsx`) restent en local : elles contiennent des extraits des documents (règle de confidentialité de l'équipe).

## Résultats

Trois passages sont prévus :

1. **Anciennes données** (1 498 chunks).
2. **Données de Nour** (1 615 chunks) : site Polytech, calendrier 2026-2027 et page inscriptions.
3. **Prompt corrigé par Meina** : à faire.

### Vérifications automatiques

| | 1. Anciennes données | 2. Données de Nour | 3. Prompt corrigé |
|---|---|---|---|
| FAQ répondues | 24/26 | **27/28** | |
| Bonne source citée (parmi les réponses) | 23/24 | **27/27** | |
| Réponses sans citation | 0 | 0 | |
| Hors sujet refusées | 24/24 | 24/24 | |
| dont refusées par le seuil / par le LLM | 22 / 2 | 22 / 2 | |
| Temps moyen d'une réponse du LLM | 224 s | 244 s | |

### Notation manuelle (questions FAQ)

| Note | 1. Anciennes données (26) | 2. Données de Nour (28) | 3. Prompt corrigé |
|---|---|---|---|
| correcte | 18 (69 %) | **22 (79 %)** | |
| partielle | 5 (19 %) | 5 (18 %) | |
| fausse | 1 (4 %) | **0** | |
| refus à tort | 2 (8 %) | **1 (4 %)** | |
| information inventée | 2 | 2 | |

### Ce que les données de Nour ont amélioré

| Question | Avant | Après | Pourquoi |
|---|---|---|---|
| Q12 Date de début des cours | partielle | correcte | Le calendrier 2026-2027 donne les dates par spécialité (il manque seulement la rentrée générale du 31 août) |
| Q14 Calendrier académique | (pas de source) | correcte | Dates des semestres et des vacances vérifiées dans le calendrier : exactes |
| Q15 Date limite d'inscription | (pas de source) | correcte | « 15 jours après la rentrée » |
| Q41 Doubles diplômes | refus à tort | correcte | La page « Étudier à l'international » cite l'UQAC et l'université Antonine (Liban) |
| Q31 Sécurité sociale + CVEC | fausse | partielle | La CAF et la MDPH, inventées au 1er passage, ont disparu ; la partie CVEC est juste |

### Problèmes restants (2e passage)

| Question | Note | Problème | À corriger dans |
|---|---|---|---|
| Q6 Niveau de français / d'anglais exigé | refus à tort | Le LLM répond HORS_SUJET alors que les sources contiennent la réponse (score 0,688) | prompt (règle 5 trop large) |
| Q31 Sécurité sociale | partielle, inventé | « Gérée par l'établissement » : faux, l'inscription se fait sur etudiant-etranger.ameli.fr (présent dans les sources) | prompt |
| Q52 Bourses de mobilité | partielle, inventé | « Aucune démarche supplémentaire » et « 2 mois avant » valent seulement pour la mobilité courte hybride, pas pour toutes les bourses | prompt |
| Q30 Coût de la vie | partielle | Pas de chiffre pour la nourriture | données |
| Q38 Pays de stage | partielle | Seulement la liste des pays Erasmus+ | données / retrieve |
| Q43 Durée de la mobilité obligatoire | partielle | 17 semaines est juste, mais la réponse mélange avec le stage de 4A | prompt |

Aucune réponse ne contient de lien ou de contact inventé : les URL citées viennent des métadonnées des passages.

## Seuil de refus (0,52)

Le seuil de `retrieve()` est appliqué sur le **meilleur score vectoriel** : en dessous de 0,52, le chatbot refuse sans appeler le LLM.

| | Score vectoriel le plus proche du seuil |
|---|---|
| Question FAQ la plus basse | 0,547 (Q34) → acceptée |
| Hors sujet les plus hauts refusés par le seuil | 0,510 (hp8), 0,506 (hp2), 0,503 (hp20) |
| Hors sujet au-dessus du seuil | 0,554 (hp13, mot de passe Instagram), 0,547 (hp16, pizzeria à Dijon) → **refusées par le LLM** |

- **Sur les deux passages, aucune question FAQ n'a été refusée par le seuil.** Le seul refus à tort (Q6) vient du LLM, avec un score de 0,688, bien au-dessus du seuil.
- Les scores FAQ et hors sujet **se chevauchent** entre 0,547 et 0,554 : aucun seuil ne peut tout séparer seul. Monter à 0,555 refuserait Q34. La 2e barrière (le LLM répond HORS_SUJET) rattrape les 2 cas restants.
- Sur les 61 questions de la FAQ, l'évaluation de Nour du 2026-11-25 (1 615 chunks, même seuil) donne 61/61 acceptées et 22/24 hors sujet refusées.
- Refuser par le seuil prend moins d'une seconde, contre environ 4 minutes pour une réponse du LLM : le seuil évite l'appel au LLM pour 22 questions hors sujet sur 24.

**Conclusion : on garde le seuil à 0,52.**

## Limites

- **Lenteur.** `qwen3:8b` sur CPU met environ 4 minutes par réponse, et jusqu'à 7 min 50 s. Un passage complet (52 questions) prend environ 2 heures.
- **Notation manuelle.** Une seule personne a noté ; la frontière entre « correcte » et « partielle » reste subjective. Les commentaires de la grille justifient chaque note.
- **Peu de réponses de référence.** Seules Q42 et Q43 ont une réponse PDIR attendue (`expected_answer`). Les autres sont jugées à partir des passages sources.
