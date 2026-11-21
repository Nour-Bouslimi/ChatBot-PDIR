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
    python -m eval.test_answers --bilan              # bilan des réponses déjà enregistrées, sans LLM
    python -m eval.test_answers --bilan --grille     # + grille Excel à noter à la main
Vérifications automatiques (check) : refus à tort, bonne source citée, réponse sans citation [n],
hors sujet bien refusé. La justesse de chaque réponse se note ensuite à la main.
Résultats : eval/results/answers_<modèle>[_<tag>].jsonl (une ligne JSON par question).
"""
import json
import re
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


def check(row: dict) -> dict:
    """Vérifications automatiques d'une réponse enregistrée (sans rappeler le LLM).

    Questions FAQ :
      - refus_a_tort  : le chatbot n'a pas répondu (type ≠ "answer")
      - source_ok     : au moins une source citée fait partie des sources attendues
      - sans_citation : réponse sans aucun numéro [n] → rien ne la relie aux documents,
                        risque d'information inventée (à relire en priorité)
    Questions hors sujet :
      - refus_ok      : le chatbot a refusé comme hors sujet (type "out_of_scope", cas A)
    La justesse de la réponse (correcte / partielle / fausse) et l'invention se jugent à la main.
    """
    if not row["in_scope"]:
        return {"refus_ok": row["type"] == "out_of_scope"}
    answered = row["type"] == "answer"
    cited = {s["source_id"] for s in row["sources"]}
    return {
        "refus_a_tort": not answered,
        "source_ok": bool(cited & set(row["expected_source"])) if answered else None,
        "sans_citation": answered and not re.search(r"\[\d+\]", row["answer"]),
    }


def print_report(rows: list[dict]) -> None:
    """Bilan des vérifications automatiques, avec la liste des questions à regarder."""
    faq = [r | check(r) for r in rows if r["in_scope"]]
    hp = [r | check(r) for r in rows if not r["in_scope"]]
    print("\n=== Bilan des vérifications automatiques ===")

    if faq:
        answered = [r for r in faq if not r["refus_a_tort"]]
        print(f"Questions FAQ ({len(faq)}) :")
        print(f"  répondues                  : {len(answered)}/{len(faq)}")
        print(f"  bonne source citée         : {sum(r['source_ok'] for r in answered)}/{len(answered)} répondues")
        print(f"  réponses sans citation [n] : {sum(r['sans_citation'] for r in answered)}")
        for r in faq:
            if r["refus_a_tort"]:
                why = ("information absente des documents (cas B)" if r["type"] == "not_found"
                       else f"{r['type']}")
                print(f"  ✗ refus à tort  Q{r['id']:<4} [{r['refused_by']}, score {r['best_vector']}] {why}")
            elif not r["source_ok"]:
                cited = ", ".join(s["source_id"] for s in r["sources"]) or "-"
                print(f"  ? autre source  Q{r['id']:<4} cite {cited}")
            if r["sans_citation"]:
                print(f"  ? sans citation Q{r['id']:<4} (à relire : information inventée ?)")

    if hp:
        print(f"Hors sujet ({len(hp)}) :")
        print(f"  refusées (out_of_scope)    : {sum(r['refus_ok'] for r in hp)}/{len(hp)}"
              f"  dont {sum(r['refused_by'] == 'seuil' for r in hp)} par le seuil,"
              f" {sum(r['refused_by'] == 'llm' for r in hp)} par le LLM")
        for r in hp:
            if not r["refus_ok"]:
                print(f"  ✗ non refusée   {r['id']:<5} type {r['type']} [score {r['best_vector']}] {r['q'][:50]}")

    if rows:
        llm = [r for r in rows if r["refused_by"] != "seuil"]
        print(f"Temps moyen : {sum(r['seconds'] for r in rows) / len(rows):.1f} s par question"
              + (f" ({sum(r['seconds'] for r in llm) / len(llm):.0f} s quand le LLM est appelé)" if llm else ""))


NOTES = ["correcte", "partielle", "fausse", "refus à tort"]
NOTE_HELP = {
    "correcte": "répond à la question ; les informations sont justes (source citée, réponse PDIR)",
    "partielle": "juste mais incomplète, trop vague, ou mélangée à une information hors sujet",
    "fausse": "contient une information erronée (montant, date, durée, démarche…)",
    "refus à tort": "le chatbot refuse alors que la question est dans le périmètre",
}


def export_grid(rows: list[dict], path: Path) -> None:
    """Grille Excel à noter à la main : une ligne par question FAQ, les hors sujet sur un 2e onglet,
    et un onglet « Résultats » qui compte les notes (formules : se met à jour pendant la notation)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    head_fill = PatternFill("solid", fgColor="D9E1F2")
    input_fill = PatternFill("solid", fgColor="FFFF99")          # cellules à remplir
    wrap = Alignment(wrap_text=True, vertical="top")

    def sheet(ws, headers, widths, data):
        ws.append(headers)
        for row in data:
            ws.append(row)
        for col, width in enumerate(widths, start=1):
            ws.column_dimensions[ws.cell(1, col).column_letter].width = width
        for line in ws.iter_rows():
            for c in line:
                c.font, c.alignment = font, wrap
        for c in ws[1]:
            c.font, c.fill = bold, head_fill
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

    wb = Workbook()
    faq = [r | check(r) for r in rows if r["in_scope"]]
    hp = [r | check(r) for r in rows if not r["in_scope"]]

    # --- Onglet FAQ : à noter ---
    ws = wb.active
    ws.title = "FAQ"
    headers = ["ID", "Public", "Question", "Réponse du chatbot", "Réponse PDIR attendue",
               "Sources attendues", "Sources citées (extraits)", "Type", "Refusé par",
               "Bonne source ? (auto)", "Note", "Inventé ?", "Commentaire"]
    data = []
    for r in faq:
        cited = "\n\n".join(
            f"{s['source_id']}{' p. ' + str(s['page']) if s.get('page') else ''} : {s['excerpt']}…"
            for s in r["sources"]) or "-"
        source_ok = "-" if r["source_ok"] is None else ("oui" if r["source_ok"] else "non")
        data.append([f"Q{r['id']}", r["public"] or "tous", r["q"], r["answer"],
                     r["expected_answer"] or "", ", ".join(r["expected_source"]), cited,
                     r["type"], r["refused_by"] or "", source_ok,
                     "refus à tort" if r["refus_a_tort"] else "", "", ""])
    sheet(ws, headers, [6, 8, 30, 60, 18, 24, 50, 12, 10, 11, 14, 10, 35], data)
    last = len(data) + 1
    for col in "KLM":
        for n in range(2, last + 1):
            ws[f"{col}{n}"].fill = input_fill
    dv_note = DataValidation(type="list", formula1=f'"{",".join(NOTES)}"', allow_blank=True)
    dv_yes = DataValidation(type="list", formula1='"oui,non"', allow_blank=True)
    ws.add_data_validation(dv_note)
    ws.add_data_validation(dv_yes)
    dv_note.add(f"K2:K{last}")
    dv_yes.add(f"L2:L{last}")

    # --- Onglet Hors sujet : vérifié automatiquement ---
    ws2 = wb.create_sheet("Hors sujet")
    sheet(ws2, ["ID", "Question", "Type", "Refusé par", "Meilleur score vectoriel", "Refus correct ?"],
          [7, 60, 14, 11, 12, 12],
          [[r["id"], r["q"], r["type"], r["refused_by"] or "", r["best_vector"],
            "oui" if r["refus_ok"] else "non"] for r in hp])
    last_hp = len(hp) + 1

    # --- Onglet Résultats : formules qui comptent les notes ---
    ws3 = wb.create_sheet("Résultats", 0)
    ws3.column_dimensions["A"].width = 34
    ws3.column_dimensions["B"].width = 10
    ws3.column_dimensions["C"].width = 10
    ws3.column_dimensions["D"].width = 80
    lines = [
        ["Grille d'évaluation des réponses du chatbot", None, None, None],
        [f"Modèle : {rows[0]['model'] if rows else '-'} | seuil de retrieve() : {MIN_VECTOR_SCORE} | "
         "réponses : eval/results/answers_<modèle>.jsonl", None, None, None],
        [None, None, None, None],
        ["Questions FAQ", "Nombre", "%", "Définition"],
    ]
    for note in NOTES:
        lines.append([note, f'=COUNTIF(FAQ!K2:K{last},"{note}")', None, NOTE_HELP[note]])
    lines += [
        ["pas encore notées", f'=COUNTBLANK(FAQ!K2:K{last})', None, None],
        ["total", f"=COUNTA(FAQ!A2:A{last})", None, None],
        [None, None, None, None],
        ["Information inventée (oui)", f'=COUNTIF(FAQ!L2:L{last},"oui")', None,
         "la réponse contient une information absente des passages cités"],
        ["Bonne source citée (auto)", f'=COUNTIF(FAQ!J2:J{last},"oui")', None,
         "parmi les réponses (hors refus)"],
        [None, None, None, None],
        ["Questions hors sujet", "Nombre", "%", None],
        ["refusées", f'=COUNTIF(\'Hors sujet\'!F2:F{last_hp},"oui")', None, "type out_of_scope (cas A)"],
        ["dont par le seuil de retrieve()", f'=COUNTIF(\'Hors sujet\'!D2:D{last_hp},"seuil")', None, None],
        ["dont par le LLM", f'=COUNTIF(\'Hors sujet\'!D2:D{last_hp},"llm")', None, None],
        ["total", f"=COUNTA('Hors sujet'!A2:A{last_hp})", None, None],
        [None, None, None, None],
        ["Comment noter", None, None,
         "Onglet FAQ, colonnes jaunes : Note (liste), Inventé ? (oui/non), Commentaire. Lire la réponse "
         "du chatbot et la comparer aux extraits des sources citées et à la réponse PDIR attendue. "
         "Les refus à tort sont déjà notés. Ce tableau se met à jour tout seul."],
    ]
    for line in lines:
        ws3.append(line)
    total_faq = 4 + len(NOTES) + 2          # ligne « total » des questions FAQ
    total_hp = total_faq + 9                # ligne « total » des hors sujet
    for n in range(5, total_faq):
        ws3[f"C{n}"] = f"=IF(B{total_faq}=0,0,B{n}/B{total_faq})"
    ws3[f"C{total_faq + 2}"] = f"=IF(B{total_faq}=0,0,B{total_faq + 2}/B{total_faq})"
    for n in range(total_hp - 3, total_hp):
        ws3[f"C{n}"] = f"=IF(B{total_hp}=0,0,B{n}/B{total_hp})"
    for line in ws3.iter_rows():
        for c in line:
            c.font = font
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if c.column == 3 and c.row > 4:
                c.number_format = "0%"
    ws3["A1"].font = Font(name="Arial", size=12, bold=True)
    for n in (4, total_hp - 4):
        for c in ws3[n]:
            c.font, c.fill = bold, head_fill

    wb.calculation.fullCalcOnLoad = True    # Excel recalcule les formules à l'ouverture
    wb.save(path)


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
    todo = [] if "--bilan" in args else [q for q in questions if q["id"] not in done]

    n_done = sum(q["id"] in done for q in questions)
    print(f"Modèle {model} | seuil retrieve {MIN_VECTOR_SCORE} | {len(questions)} questions, "
          f"{n_done} déjà faites, {len(todo)} à poser → {out}\n")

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
    print_report(rows)
    if "--grille" in args:
        grid = out.with_name(out.stem.replace("answers_", "grille_") + ".xlsx")
        if grid.exists():
            print(f"\n{grid} existe déjà : supprimez-le ou renommez-le d'abord (il contient peut-être vos notes).")
        else:
            export_grid(rows, grid)
            print(f"\nGrille à noter → {grid}")


if __name__ == "__main__":
    main(sys.argv[1:])
