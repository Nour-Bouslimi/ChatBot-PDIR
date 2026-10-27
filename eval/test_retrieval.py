"""Évaluation de la recherche : retrouve-t-on la bonne source pour les questions de la FAQ PDIR ?

Utilise eval/questions.yaml :
  - questions avec expected_source renseigné : la recherche doit renvoyer un chunk d'une de ces sources
  - questions hors périmètre (expected_source: none) : on relève le meilleur score obtenu,
    pour aider à fixer un seuil de refus

Métriques :
  - hit@1 : la 1re réponse vient d'une source attendue
  - hit@k : une source attendue est dans les k premières réponses
  - MRR   : moyenne de 1/rang de la première bonne réponse (1 = toujours 1re, 0 = jamais trouvée)

Usage :
    python -m eval.test_retrieval              # recherche vectorielle seule, k=5
    python -m eval.test_retrieval --k 10
    python -m eval.test_retrieval --tag reglement   # nomme l'essai (évite d'écraser un résultat du jour)
Les résultats détaillés sont enregistrés dans eval/results/retrieval_<mode>_<date>[_<tag>].json.
"""
import json
import sys
from datetime import date
from pathlib import Path

import yaml

from src.indexing.vector_store import search_vector

QUESTIONS = Path("eval/questions.yaml")
RESULTS_DIR = Path("eval/results")

# Fonctions de recherche comparables : même signature (question, k, filters) -> [{"chunk", "score"}]
# Le module retriever (recherche hybride) viendra s'ajouter ici.
SEARCHERS = {"vector": search_vector}


def evaluate(search, k: int) -> dict:
    questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    rows, out_of_scope = [], []

    for q in questions:
        expected = q.get("expected_source")
        if not expected:
            continue                                   # source pas encore renseignée
        public = None if q["public"] == "tous" else q["public"]
        hits = search(q["q"], k=k, filters={"public": public})
        sources = [h["chunk"]["source_id"] for h in hits]

        if expected == "none":
            out_of_scope.append({"id": q["id"], "q": q["q"], "top_score": hits[0]["score"],
                                 "top_source": sources[0]})
            continue

        rank = next((i for i, s in enumerate(sources, 1) if s in expected), None)
        rows.append({"id": q["id"], "q": q["q"], "rank": rank, "top_score": hits[0]["score"],
                     "top_chunks": [h["chunk"]["id"] for h in hits[:3]]})

    n = len(rows)
    return {
        "k": k,
        "n_questions": n,
        "hit@1": sum(r["rank"] == 1 for r in rows) / n,
        f"hit@{k}": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "questions": rows,
        "hors_perimetre": out_of_scope,
    }


def main(args: list[str]) -> None:
    k = int(args[args.index("--k") + 1]) if "--k" in args else 5
    mode = args[args.index("--mode") + 1] if "--mode" in args else "vector"
    tag = args[args.index("--tag") + 1] if "--tag" in args else ""
    res = evaluate(SEARCHERS[mode], k)

    for r in res["questions"]:
        mark = f"✓ rang {r['rank']}" if r["rank"] else f"✗ absent du top {k}"
        print(f"{mark:16} Q{r['id']:<3} [{r['top_score']:.3f}] {r['q'][:70]}")
        if not r["rank"]:
            print(f"{'':16} trouvé : {', '.join(r['top_chunks'])}")
    print()
    for r in res["hors_perimetre"]:
        print(f"{'hors périmètre':16} {r['id']:<4} [{r['top_score']:.3f}] {r['q'][:60]} → {r['top_source']}")

    print(f"\n=== {mode} | {res['n_questions']} questions | hit@1 = {res['hit@1']:.0%} | "
          f"hit@{k} = {res[f'hit@{k}']:.0%} | MRR = {res['mrr']:.2f} ===")
    if res["questions"] and res["hors_perimetre"]:
        min_ok = min(r["top_score"] for r in res["questions"] if r["rank"])
        max_out = max(r["top_score"] for r in res["hors_perimetre"])
        print(f"Score le plus bas d'une bonne réponse : {min_ok:.3f} | "
              f"score le plus haut hors périmètre : {max_out:.3f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"retrieval_{mode}_{date.today()}{'_' + tag if tag else ''}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Détails → {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
