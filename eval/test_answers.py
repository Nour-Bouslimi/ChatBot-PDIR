"""Évaluation de bout en bout : on pose les questions au chatbot complet (answer() de
src/rag/pipeline.py = recherche hybride + LLM) et on enregistre ses réponses.

Questions :
  - faq : questions de la FAQ PDIR avec une source attendue (eval/questions.yaml)
          → le chatbot doit répondre (type "answer") en citant une de ces sources
  - hp  : questions hors périmètre (eval/hors_perimetre.yaml)
          → le chatbot doit refuser (type "out_of_scope", cas A)

Pour chaque question on enregistre : la réponse, son type (answer / greeting / out_of_scope /
not_found), les sources citées, le temps, et pour un refus, qui a refusé :
  « seuil » = retrieve() n'a rien renvoyé (pas d'appel au LLM)
  « llm »   = des passages ont été trouvés, mais le LLM a répondu qu'il ne pouvait pas répondre
Cela sert à ajuster le seuil de pertinence.

Le LLM local est lent (plusieurs minutes par réponse) : chaque réponse est écrite dans le fichier
dès qu'elle est obtenue. Si le script est interrompu (Ctrl+C, coupure), il suffit de le relancer
avec les mêmes options : les questions déjà faites sont sautées.

Usage :
    python -m eval.test_answers                      # faq + hp, modèle de config.yaml
    python -m eval.test_answers --set hp             # faq | hp | all
    python -m eval.test_answers --ids 42,43,hp1      # quelques questions seulement
    python -m eval.test_answers --model llama3.2:3b  # autre modèle Ollama
    python -m eval.test_answers --tag essai2         # nomme l'essai (autre fichier de résultats)
Résultats : eval/results/answers_<modèle>[_<tag>].jsonl (une ligne JSON par question).
"""
import json
import sys
import time
from pathlib import Path

import yaml

from eval.test_retrieval import QUESTIONS, RESULTS_DIR
from src.indexing.vector_store import search_vector
from src.rag.pipeline import answer, retrieve
from src.rag.retriever import MIN_VECTOR_SCORE

OUT_OF_SCOPE = Path("eval/hors_perimetre.yaml")
CONFIG = Path("config.yaml")


def _public(q: dict) -> str | None:
    return None if q.get("public", "tous") == "tous" else q["public"]


def load_questions(which: str = "all") -> list[dict]:
    """Questions à poser, au même format : id, q, public, in_scope, expected_source, expected_answer."""
    questions = []
    if which in ("faq", "all"):
        for q in yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]:
            expected = q.get("expected_source")
            if not expected or expected == "none":      # source pas renseignée, ou hp de la FAQ
                continue
            questions.append({"id": str(q["id"]), "q": q["q"], "public": _public(q),
                              "in_scope": True, "expected_source": expected,
                              "expected_answer": q.get("expected_answer")})
    if which in ("hp", "all"):
        for q in yaml.safe_load(OUT_OF_SCOPE.read_text(encoding="utf-8"))["questions"]:
            questions.append({"id": q["id"], "q": q["q"], "public": _public(q),
                              "in_scope": False, "expected_source": None, "expected_answer": None})
    return questions


def results_path(model: str, tag: str = "") -> Path:
    name = model.replace(":", "-").replace("/", "-")
    return RESULTS_DIR / f"answers_{name}{'_' + tag if tag else ''}.jsonl"


def load_done(path: Path) -> dict[str, dict]:
    """Réponses déjà enregistrées (pour reprendre un essai interrompu)."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def ask(q: dict, model: str) -> dict:
    """Pose une question au chatbot et renvoie la ligne de résultat."""
    best = search_vector(q["q"], k=1, filters={"public": q["public"]})
    passed_threshold = bool(retrieve(q["q"], public=q["public"]))   # ~0,2 s, sans LLM

    start = time.perf_counter()
    res = answer(q["q"], public=q["public"], model=model)
    seconds = round(time.perf_counter() - start, 1)

    refused = res["type"] in ("out_of_scope", "not_found")
    return {
        **q,
        "model": model,
        "type": res["type"],
        "found": res["found"],
        "refused_by": ("llm" if passed_threshold else "seuil") if refused else None,
        "best_vector": round(best[0]["score"], 3) if best else None,
        "seconds": seconds,
        "sources": res["sources"],
        "answer": res["answer"],
    }


def main(args: list[str]) -> None:
    which = args[args.index("--set") + 1] if "--set" in args else "all"
    ids = args[args.index("--ids") + 1].split(",") if "--ids" in args else None
    tag = args[args.index("--tag") + 1] if "--tag" in args else ""
    model = (args[args.index("--model") + 1] if "--model" in args
             else yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["llm"]["model"])

    questions = load_questions("all" if ids else which)
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    out = results_path(model, tag)
    done = load_done(out)
    todo = [q for q in questions if q["id"] not in done]

    print(f"Modèle {model} | seuil retrieve {MIN_VECTOR_SCORE} | {len(questions)} questions, "
          f"{len(questions) - len(todo)} déjà faites, {len(todo)} à poser → {out}\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for n, q in enumerate(todo, start=1):
        print(f"[{n}/{len(todo)}] {q['id']:<5} {q['q'][:70]}", flush=True)
        row = ask(q, model)
        with out.open("a", encoding="utf-8") as f:        # écrit tout de suite : rien n'est perdu
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done[q["id"]] = row
        expected = "answer" if q["in_scope"] else "out_of_scope"
        by = f" ({row['refused_by']})" if row["refused_by"] else ""
        print(f"        {'✓' if row['type'] == expected else '✗'} {row['type']}{by}  {row['seconds']} s  "
              f"sources : {', '.join(s['source_id'] for s in row['sources']) or '-'}", flush=True)

    rows = [done[q["id"]] for q in questions if q["id"] in done]
    faq = [r for r in rows if r["in_scope"]]
    hp = [r for r in rows if not r["in_scope"]]
    print("\n=== Bilan ===")
    if faq:
        print(f"Questions FAQ : {sum(r['type'] == 'answer' for r in faq)}/{len(faq)} répondues")
    if hp:
        print(f"Hors sujet    : {sum(r['type'] == 'out_of_scope' for r in hp)}/{len(hp)} refusées (cas A)")
    if rows:
        print(f"Temps moyen   : {sum(r['seconds'] for r in rows) / len(rows):.1f} s par question")


if __name__ == "__main__":
    main(sys.argv[1:])
