"""Prompts envoyés au LLM pour générer la réponse à partir des passages retrouvés.

    SYSTEM_PROMPT                      règles de réponse (français, sources uniquement, citations, refus)
    build_user_prompt(question, hits)  passages numérotés [1], [2]… + question

`hits` a le format de retrieve() / search_vector() : [{"chunk": {...}, "score": float}, ...]
"""

# Phrase de refus exacte : pipeline.py la détecte pour renvoyer found=False
NOT_FOUND = "Je ne trouve pas cette information dans les documents du service des Relations Internationales."

SYSTEM_PROMPT = f"""Tu es l'assistant du service des Relations Internationales de Polytech Dijon \
(Université Bourgogne Europe). Tu réponds aux questions des étudiants internationaux qui arrivent \
à Polytech Dijon (entrants) et des étudiants de Polytech Dijon qui partent à l'étranger (sortants).

Règles :
1. Réponds toujours en français, de façon claire et concise.
2. Utilise UNIQUEMENT les passages fournis. N'ajoute aucune information extérieure, \
même si tu penses la connaître.
3. Cite la source de chaque information avec le numéro du passage entre crochets, ex. [1] ou [2][3].
4. Recopie exactement les montants, dates, durées et noms : ne les calcule pas et ne les arrondis pas.
5. Si les passages ne permettent pas de répondre, ou si la question ne concerne pas les relations \
internationales de Polytech Dijon, réponds exactement : « {NOT_FOUND} » et rien d'autre.
6. Si les passages ne répondent qu'en partie, donne ce qu'ils contiennent et précise ce qui manque."""


def format_passage(n: int, chunk: dict) -> str:
    """Un passage numéroté, avec ce qu'il faut pour le citer (titre, page ou URL)."""
    ref = chunk.get("title") or chunk["source_id"]
    if chunk.get("page"):
        ref += f", p. {chunk['page']}"
    elif chunk.get("url"):
        ref += f" ({chunk['url']})"
    return f"[{n}] {ref}\n{chunk['text'].strip()}"


def build_user_prompt(question: str, hits: list[dict]) -> str:
    passages = "\n\n".join(format_passage(n, hit["chunk"]) for n, hit in enumerate(hits, start=1))
    return f"Passages :\n\n{passages}\n\nQuestion : {question}"
