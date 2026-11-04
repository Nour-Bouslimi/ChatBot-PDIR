"""Comparatif des LLM de réponse : mêmes questions, même recherche, seul le modèle change.

Pour chaque modèle et chaque question, on relève :
  - le temps de réponse (recherche + génération) ;
  - found : la question est-elle acceptée (FAQ) ou refusée (hors sujet) comme attendu ?
  - les sources citées ([1], [2]…) ;
  - la réponse complète, à relire pour juger la qualité du français et l'exactitude.

Questions : 3 questions de la FAQ (eval/questions.yaml) + 2 questions hors sujet
qui passent le seuil de la recherche hybride (seul le prompt peut les refuser).

Usage :
    python -m eval.compare_models                              # qwen3:8b, qwen3:4b, llama3.2:3b
    python -m eval.compare_models --models qwen3:4b,llama3.2:3b
    python -m eval.compare_models --tag essai2                 # nomme l'essai
Les résultats détaillés sont enregistrés dans eval/results/compare_models_<date>[_<tag>].json.
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

import yaml

from src.rag.pipeline import answer

QUESTIONS = Path("eval/questions.yaml")
RESULTS_DIR = Path("eval/results")
MODELS = ["qwen3:8b", "qwen3:4b", "llama3.2:3b"]

FAQ_IDS = [22, 42, 52]          # logement CROUS (entrant), durée du stage 4A, bourses de mobilité
OUT_OF_SCOPE = [
    "Comment récupérer le mot de passe de mon compte Instagram ?",
    "Quelle est la meilleure pizzeria de Dijon ?",
]


def load_questions() -> list[dict]:
    faq = {q["id"]: q for q in yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]}
    questions = [
        {"id": f"Q{i}", "q": faq[i]["q"], "public": None if faq[i]["public"] == "tous" else faq[i]["public"],
         "expected_found": True, "expected_answer": faq[i].get("expected_answer")}
        for i in FAQ_IDS
    ]
    questions += [
        {"id": f"hs{n}", "q": q, "public": None, "expected_found": False}
        for n, q in enumerate(OUT_OF_SCOPE, start=1)
    ]
    return questions


def run(model: str, questions: list[dict]) -> dict:
    rows = []
    for q in questions:
        print(f"[{model}] {q['id']:<4} {q['q'][:60]}…", flush=True)
        start = time.perf_counter()
        res = answer(q["q"], public=q["public"], model=model)
        seconds = round(time.perf_counter() - start, 1)
        ok = res["found"] == q["expected_found"]
        print(f"   {'✓' if ok else '✗'} found={res['found']}  {seconds} s  "
              f"sources={len(res['sources'])}", flush=True)
        rows.append({**q, "found": res["found"], "ok": ok, "seconds": seconds,
                     "sources": [s["source_id"] for s in res["sources"]], "answer": res["answer"]})

    return {
        "model": model,
        "ok": sum(r["ok"] for r in rows),
        "n": len(rows),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
        "questions": rows,
    }


def main(args: list[str]) -> None:
    models = args[args.index("--models") + 1].split(",") if "--models" in args else MODELS
    tag = args[args.index("--tag") + 1] if "--tag" in args else ""
    questions = load_questions()
    results = [run(m, questions) for m in models]

    print("\n=== Comparatif ===")
    print(f"{'Modèle':14} {'found correct':>14} {'temps moyen':>12}")
    for r in results:
        print(f"{r['model']:14} {r['ok']:>8}/{r['n']:<5} {r['mean_seconds']:>10} s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"compare_models_{date.today()}{'_' + tag if tag else ''}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Réponses complètes → {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
