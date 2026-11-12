"""Messages de politesse et questions sur le chatbot, reconnus sans appeler le LLM (réponse immédiate).

    small_talk(question) -> str | None   réponse toute faite, ou None si c'est une vraie question

Seuls les messages composés UNIQUEMENT de politesse sont reconnus : « Bonjour, quel est le montant
de la bourse ? » reste une vraie question et passe par la recherche.
"""
import re
import unicodedata

INTRO = ("Je suis le chatbot du service des Relations Internationales de **Polytech Dijon**. "
         "Je réponds à vos questions sur les mobilités à l'étranger (stages, semestres, bourses Erasmus+, "
         "Polytech Green…) et sur l'accueil des étudiants internationaux (admission, visa, logement, "
         "Campus France…), à partir des documents officiels du service.")

REPLIES = {
    "hello": f"Bonjour ! {INTRO}\n\nQuelle est votre question ?",
    "thanks": "Avec plaisir ! N'hésitez pas si vous avez une autre question.",
    "welcome": "N'hésitez pas si vous avez une autre question.",
    "bye": "Au revoir, et bonne continuation dans votre projet de mobilité !",
    "identity": f"{INTRO}\n\nPosez-moi votre question, je vous indiquerai aussi la source de chaque information.",
}

# Mots de politesse, après normalisation (minuscules, sans accents ni ponctuation)
WORDS = {
    "hello": {"bonjour", "salut", "bonsoir", "coucou", "hello", "hey", "hi", "yo", "slt", "bjr", "cc"},
    "thanks": {"merci", "thanks", "thx", "mrc"},
    "welcome": {"rien"},  # « de rien »
    "bye": {"revoir", "bye", "ciao", "bientot", "adieu", "journee", "soiree"},  # « bonne journée »
}
# Mots qui peuvent accompagner la politesse sans en faire une vraie question
FILLER = {"a", "au", "de", "beaucoup", "bcp", "bien", "tout", "le", "monde", "vous", "toi", "madame",
          "monsieur", "chatbot", "bot", "encore", "infiniment", "bonne", "et", "ok",
          "super", "parfait", "top", "d", "accord", "daccord"}

IDENTITY = re.compile(
    r"\bqui (es|etes) (tu|vous)\b|\b(tu es|vous etes|t es) qui\b|\bpresente(z)? (toi|vous)\b"
    r"|\bque (peux|pouvez|sais|savez) (tu|vous) faire\b|\b(tu sers|vous servez) a quoi\b"
    r"|\bc est quoi (ce|le) (chatbot|bot)\b|\b(tu es|vous etes) (un robot|une ia|un bot|un chatbot)\b"
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def small_talk(question: str) -> str | None:
    text = _normalize(question)
    if not text:
        return None
    if IDENTITY.search(text) and len(text.split()) <= 10:
        return REPLIES["identity"]

    words = set(text.split())
    kinds = [kind for kind, vocab in WORDS.items() if words & vocab]
    if not kinds or words - FILLER - set().union(*WORDS.values()):
        return None  # pas de politesse, ou une vraie question en plus
    # « Merci, au revoir » → on répond à la fin du message ; « Bonjour » seul → présentation
    for kind in ("bye", "thanks", "welcome", "hello"):
        if kind in kinds:
            return REPLIES[kind]
