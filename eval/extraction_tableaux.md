# Évaluation : extraction des tableaux en image par un modèle de vision

**Date :** 2026-10-27
**Document :** Forum International – Polytech Dijon (PDF), pages 16 à 19 (grilles des bourses Erasmus+ 2026-2027, insérées en image : aucun texte extractible par `load_pdf.py`)
**Script :** `src/ingestion/extract_tables.py`
**Modèle :** `qwen2.5vl:7b` via Ollama, en local (GPU GTX 1650, 4 Go), température 0, rendu des pages à 150 dpi, `num_ctx` 8192

## Résultat du modèle seul (avant correction humaine)

| Page | Contenu | Montants lus | Erreurs du modèle |
|---|---|---|---|
| 16 | Frais de voyage – études (3 lignes × 2 colonnes) | 6/6 exacts | Tableau « mis à plat » sur une seule colonne : les distances, puis les montants « sans », puis « avec » → association distance / montant perdue |
| 17 | Frais de séjour – études (9 lignes × 4 colonnes) | 30/30 exacts | En-tête de 1er niveau perdu (« Étudiant non boursier Crous » / « Étudiant boursier Crous (AMI comprise) ») → impossible de savoir à quel statut correspond chaque montant |
| 18 | Frais de voyage – stage (3 lignes × 2 colonnes) | 6/6 exacts | Même mise à plat que la page 16 |
| 19 | Frais de séjour – stage (6 lignes × 6 colonnes, cellules fusionnées) | Montants lus exacts, mais placement faux | 1er essai : échec (« token repeat limit reached », le modèle boucle). 2e essai (consigne renforcée) : la cellule fusionnée « 0 € » (non éligibles, pas de financement) omise sur 2 lignes → colonnes décalées (ex. 2 100 € attribué à la mauvaise catégorie) ; lignes « Autres pays » mal placées ; note \* tronquée (« les étudiants boursiers échelon 6 ou 7 » supprimé) |

## Problèmes techniques rencontrés

1. **Contexte trop petit** : à 200 dpi, une page = 4 191 tokens > 4 096 (contexte par défaut d'Ollama) → passage à 150 dpi et `num_ctx: 8192`.
2. **Boucle de répétition** sur le tableau le plus complexe (page 19) → relance avec une consigne précisant les en-têtes multi-niveaux.

## Conclusions

- **Lecture des caractères : fiable.** Aucun chiffre mal lu sur les 4 pages (pas de 1 300 lu 1 800, etc.).
- **Structure des tableaux : non fiable.** Erreurs sur les 4 pages : colonnes fusionnées, en-têtes multi-niveaux perdus, cellules fusionnées omises → décalage des montants.
- **Risque :** sans vérification, le chatbot aurait pu annoncer un montant de bourse faux à un étudiant (erreur plausible donc difficile à détecter).
- **Décision :** chaque transcription est **corrigée puis vérifiée par l'équipe** en la comparant à l'image du PDF, avant indexation (`extract_tables.py --verified`). Seules les versions vérifiées (`data/processed/review/`) alimentent le chatbot.

## Pistes d'amélioration (si le temps le permet)

- Comparer avec `qwen2.5vl:3b` (plus rapide, probablement moins précis) ou un modèle plus grand.
- Rogner l'image sur le tableau seul (moins de tokens, moins de bruit).
- Demander au PDIR les grilles au format texte/Excel : solution la plus fiable.
