"""Évaluation du module retriever (recherche hybride) : la bonne source est-elle dans le top k ?

Réutilise evaluate() de eval/test_retrieval.py (mêmes questions, mêmes métriques que l'évaluation
de l'index vectoriel) et ajoute :
  1. la comparaison vecteurs seuls / BM25 seul / hybride RRF (hit@1, hit@k, MRR)
  2. l'effet du poids de la fusion (part des vecteurs : 0,3 / 0,5 / 0,7)
  3. le seuil de pertinence de retrieve() :
     - questions de la FAQ (eval/questions.yaml, toutes celles dans le périmètre) : doivent être acceptées
     - questions hors périmètre (eval/hors_perimetre.yaml) : doivent être refusées (retrieve() → [])

Usage :
    python -m eval.test_retriever
    python -m eval.test_retriever --k 10
    python -m eval.test_retriever --tag essai2      # nomme l'essai (évite d'écraser un résultat du jour)
Les résultats détaillés sont enregistrés dans eval/results/retriever_<date>[_<tag>].json.
"""
import json
import sys
from datetime import date
from functools import partial
from pathlib import Path

import yaml

from eval.test_retrieval import QUESTIONS, RESULTS_DIR, evaluate
from src.indexing.vector_store import search_vector
from src.rag.retriever import MIN_VECTOR_SCORE, retrieve, search_bm25, search_hybrid

OUT_OF_SCOPE = Path("eval/hors_perimetre.yaml")
WEIGHTS = [0.3, 0.5, 0.7]


def _public(q: dict) -> str | None:
    return None if q["public"] == "tous" else q["public"]


def compare_searches(k: int) -> dict:
    """Mêmes métriques pour chaque recherche, sur les questions avec expected_source."""
    searchers = {"vector": search_vector, "bm25": search_bm25, "hybrid": search_hybrid}
    searchers |= {f"hybrid_w{w}": partial(search_hybrid, weight=w) for w in WEIGHTS}
    return {name: evaluate(search, k) for name, search in searchers.items()}


def evaluate_threshold() -> dict:
    """Décision de retrieve() : passages renvoyés (accepté) ou [] (refusé)."""
    in_scope = [q for q in yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]
                if q.get("expected_source") != "none"]
    out_of_scope = yaml.safe_load(OUT_OF_SCOPE.read_text(encoding="utf-8"))["questions"]

    def best_vector(q):
        return search_vector(q["q"], k=1, filters={"public": _public(q)})[0]["score"]

    rows = [{"id": q["id"], "q": q["q"], "in_scope": True, "best_vector": best_vector(q),
             "accepted": bool(retrieve(q["q"], public=_public(q)))} for q in in_scope]
    rows += [{"id": q["id"], "q": q["q"], "in_scope": False, "best_vector": best_vector(q),
              "accepted": bool(retrieve(q["q"], public=_public(q)))} for q in out_of_scope]

    ok = [r for r in rows if r["in_scope"]]
    out = [r for r in rows if not r["in_scope"]]
    return {
        "min_vector_score": MIN_VECTOR_SCORE,
        "in_scope_accepted": sum(r["accepted"] for r in ok), "n_in_scope": len(ok),
        "out_of_scope_refused": sum(not r["accepted"] for r in out), "n_out_of_scope": len(out),
        "lowest_in_scope": min(r["best_vector"] for r in ok),
        "highest_out_of_scope": max(r["best_vector"] for r in out),
        "questions": rows,
    }


def main(args: list[str]) -> None:
    k = int(args[args.index("--k") + 1]) if "--k" in args else 5
    tag = args[args.index("--tag") + 1] if "--tag" in args else ""

    print(f"1. Comparaison des recherches (k = {k})\n")
    searches = compare_searches(k)
    n = searches["vector"]["n_questions"]
    print(f"{'recherche':14} {'hit@1':>6} {f'hit@{k}':>6} {'MRR':>5}   absentes du top {k}")
    for name, res in searches.items():
        missing = [f"Q{r['id']}" for r in res["questions"] if not r["rank"]]
        print(f"{name:14} {res['hit@1']:>6.0%} {res[f'hit@{k}']:>6.0%} {res['mrr']:>5.2f}   "
              f"{', '.join(missing) or '-'}")
    print(f"({n} questions avec source attendue ; hybrid = poids de config.yaml)")

    vec = {r["id"]: r["rank"] for r in searches["vector"]["questions"]}
    hyb = {r["id"]: r["rank"] for r in searches["hybrid"]["questions"]}
    changes = [f"Q{i} {vec[i] or '-'}→{hyb[i] or '-'}" for i in vec if vec[i] != hyb[i]]
    print(f"Rangs modifiés vecteurs → hybride : {', '.join(changes) or 'aucun'}")

    print(f"\n2. Seuil de pertinence de retrieve() (meilleur score vectoriel ≥ {MIN_VECTOR_SCORE})\n")
    thr = evaluate_threshold()
    print(f"Questions FAQ acceptées      : {thr['in_scope_accepted']}/{thr['n_in_scope']}")
    print(f"Questions hors sujet refusées : {thr['out_of_scope_refused']}/{thr['n_out_of_scope']}")
    print(f"Score le plus bas d'une question FAQ : {thr['lowest_in_scope']:.3f} | "
          f"le plus haut hors sujet : {thr['highest_out_of_scope']:.3f}")
    for r in thr["questions"]:
        if r["accepted"] != r["in_scope"]:
            what = "FAQ refusée" if r["in_scope"] else "hors sujet acceptée"
            print(f"  ✗ {what:20} {r['id']:<5} [{r['best_vector']:.3f}] {r['q'][:60]}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"retriever_{date.today()}{'_' + tag if tag else ''}.json"
    out.write_text(json.dumps({"k": k, "searches": searches, "threshold": thr},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDétails → {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
