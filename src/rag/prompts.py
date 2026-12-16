"""Prompts envoyés au LLM pour générer la réponse à partir des passages retrouvés.

    SYSTEM_PROMPT                      règles de réponse (français, sources uniquement, citations, refus)
    build_user_prompt(question, hits)  passages numérotés [1], [2]… + question
    OUT_OF_SCOPE, not_found_message()  messages de refus affichés (hors sujet / information absente)

`hits` a le format de retrieve() / search_vector() : [{"chunk": {...}, "score": float}, ...]
"""

# Réponses exactes du LLM quand il ne peut pas répondre : pipeline.py les détecte pour renvoyer found=False
NOT_FOUND = "Je ne trouve pas cette information dans les documents du service des Relations Internationales."
OUT_OF_SCOPE_TAG = "HORS_SUJET"

# Messages affichés à l'étudiant (Markdown)
OUT_OF_SCOPE = """Je ne peux répondre qu'aux questions liées aux **Relations Internationales de Polytech Dijon** : \
les mobilités à l'étranger (stages, semestres, bourses Erasmus+, Polytech Green…) et l'accueil des étudiants \
internationaux (admission, visa, logement, Campus France…).

Essayez par exemple : *« Quel est le montant de la bourse Erasmus+ pour un stage en Allemagne ? »*"""

RI_CONTACTS = {
    "sortant": "exchange.outgoing.students@ube.fr",
    "entrant": "exchange.incoming.students@ube.fr",
}


def not_found_message(public: str | None) -> str:
    """Cas B : la question est dans le périmètre, mais la réponse n'est pas dans les documents."""
    if public in RI_CONTACTS:
        contact = RI_CONTACTS[public]
    else:
        contact = f"{RI_CONTACTS['sortant']} (départs) ou {RI_CONTACTS['entrant']} (arrivées)"
    return f"{NOT_FOUND}\n\nPour obtenir cette information, contactez le service des Relations Internationales : {contact}."

SYSTEM_PROMPT = f"""Tu es l'assistant du service des Relations Internationales de Polytech Dijon \
(Université Bourgogne Europe). Tu réponds aux questions des étudiants internationaux qui arrivent \
à Polytech Dijon (entrants) et des étudiants de Polytech Dijon qui partent à l'étranger (sortants).

Règles :
1. Réponds toujours en français, de façon claire et concise.
2. Utilise UNIQUEMENT les passages fournis. N'ajoute aucune information extérieure, \
même si tu penses la connaître.
3. Cite la source de chaque information avec le numéro du passage entre crochets, ex. [1] ou [2][3].
4. Recopie exactement les montants, dates, durées et noms : ne les calcule pas et ne les arrondis pas.
5. Si les passages donnent des réponses différentes selon la situation (statut étudiant ou apprenti, \
spécialité, année, étudiant entrant ou sortant…) et que la question ne précise pas laquelle, \
donne chaque cas séparément au lieu d'en choisir un. Avant de répondre, vérifie chaque passage : \
s'il porte sur la même question pour une autre situation, il doit apparaître dans ta réponse. \
Exemple : si un passage donne la rentrée « sous statut étudiant » et un autre « sous statut apprenti \
(alternance) », réponds avec les deux dates, chacune avec sa situation.
6. Ne rattache une information (montant, date, condition) qu'à la formation ou au cas dont parle \
explicitement le texte du passage, pas seulement d'après son titre.
7. Si la question n'a aucun rapport avec les études, la mobilité internationale ou l'accueil des \
étudiants à Polytech Dijon (ex. restaurants, réseaux sociaux, culture générale), réponds exactement : \
{OUT_OF_SCOPE_TAG} et rien d'autre.
8. Si la question concerne bien ces sujets mais que les passages ne permettent pas d'y répondre, \
réponds exactement : « {NOT_FOUND} » et rien d'autre.
9. Si les passages ne répondent qu'en partie, donne ce qu'ils contiennent, précise ce qui manque \
et invite l'étudiant à contacter le service des Relations Internationales pour le reste."""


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
