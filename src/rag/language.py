"""Langue de la question : le chatbot répond en anglais à une question en anglais, sinon en français.

    detect_language(text) -> "fr" | "en"
    french_keywords(text) -> str   mots-clés français d'une question en anglais (pour la recherche)

Méthode simple, sans modèle : on compte les petits mots très courants propres à chaque langue
(articles, pronoms, mots interrogatifs…). Les accents comptent pour le français. En cas de doute
(égalité, question d'un seul mot comme « Erasmus ? »), on garde le français, langue du service.
"""
import re

FRENCH = {
    "le", "la", "les", "un", "une", "des", "du", "de", "au", "aux", "et", "ou", "est", "sont", "je", "j",
    "tu", "il", "elle", "nous", "vous", "ils", "mon", "ma", "mes", "ton", "ta", "votre", "vos", "notre",
    "ce", "cet", "cette", "ces", "quel", "quelle", "quels", "quelles", "comment", "combien", "quand",
    "pourquoi", "qui", "que", "qu", "quoi", "dois", "doit", "faut", "peux", "puis", "peut", "avec",
    "pour", "dans", "sur", "sans", "par", "pas", "ne", "en", "y", "si", "mais", "aussi", "très", "chez",
    "étudiant", "étudiants", "stage", "bourse", "année", "logement", "frais", "inscription", "partir",
}
ENGLISH = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were", "be", "i", "you", "he", "she", "we",
    "they", "my", "your", "our", "their", "this", "that", "these", "those", "what", "which", "how",
    "when", "where", "why", "who", "whom", "do", "does", "did", "can", "could", "should", "would",
    "will", "must", "need", "have", "has", "with", "for", "of", "to", "in", "at", "from", "about",
    "there", "any", "much", "many", "not", "if", "also", "it", "me", "am", "get", "student", "students",
    "internship", "grant", "scholarship", "year", "housing", "fees", "abroad", "apply", "study",
}
WORD = re.compile(r"[a-zà-ÿœæ]+")
ACCENTS = re.compile(r"[éèêëàâîïôûùüçœ]")


def detect_language(text: str) -> str:
    text = text.lower()
    words = WORD.findall(text)
    french = sum(w in FRENCH for w in words) + len(ACCENTS.findall(text))
    english = sum(w in ENGLISH for w in words)
    return "en" if english > french else "fr"


# Lexique anglais -> français des mots du domaine. Les documents sont en français : la recherche par sens
# (bge-m3) comprend l'anglais, mais pas la recherche par mots-clés (BM25), qui a besoin des mots français.
GLOSSARY = {
    r"grants?|scholarships?|funding|financial aid": "bourse aide financière montant",
    r"internships?|work placements?": "stage",
    r"semesters?|exchange|study abroad|studies": "semestre études mobilité",
    r"abroad": "étranger",
    r"tuition|fees?|registration|enrol(?:l?ment)?": "frais d'inscription",
    r"housing|accommodation|room|residence|flat|apartment": "logement",
    r"guarantor": "garant",
    r"insurance": "assurance",
    r"health": "santé",
    r"bank account": "compte bancaire",
    r"residence permit": "titre de séjour",
    r"deadline": "date limite",
    r"applications?|apply": "candidature",
    r"admission|admitted": "admission",
    r"classes|start of (?:the )?(?:school )?year|back to school": "rentrée cours",
    r"calendar": "calendrier",
    r"holidays?": "vacances",
    r"exams?": "examens",
    r"internship report|report": "rapport",
    r"agreement": "convention",
    r"double degrees?|dual degrees?": "double diplôme",
    r"partner universit(?:y|ies)|partners?": "universités partenaires",
    r"french (?:classes|courses|lessons)": "cours de français",
    r"cost of living": "coût de la vie budget",
    r"duration|how long": "durée",
    r"welcome|orientation|buddy": "accueil parrainage",
    r"germany": "Allemagne", r"austria": "Autriche", r"belgium": "Belgique", r"denmark": "Danemark",
    r"finland": "Finlande", r"ireland": "Irlande", r"iceland": "Islande", r"italy": "Italie",
    r"netherlands|holland": "Pays-Bas", r"norway": "Norvège", r"sweden": "Suède", r"cyprus": "Chypre",
    r"spain": "Espagne", r"estonia": "Estonie", r"greece": "Grèce", r"latvia": "Lettonie", r"malta": "Malte",
    r"slovakia": "Slovaquie", r"slovenia": "Slovénie", r"czech": "Tchéquie", r"bulgaria": "Bulgarie",
    r"croatia": "Croatie", r"hungary": "Hongrie", r"lithuania": "Lituanie", r"macedonia": "Macédoine",
    r"poland": "Pologne", r"romania": "Roumanie", r"serbia": "Serbie", r"turkey|t[üu]rkiye": "Turquie",
    r"switzerland": "Suisse", r"united kingdom|uk|england|scotland": "Royaume-Uni",
    r"united states|usa|u\.s\.a?\.?": "États-Unis", r"mexico": "Mexique", r"brazil": "Brésil", r"japan": "Japon",
    r"south korea|korea": "Corée du Sud", r"china": "Chine", r"morocco": "Maroc", r"tunisia": "Tunisie",
    r"algeria": "Algérie", r"senegal": "Sénégal", r"lebanon": "Liban",
    r"4th year|fourth year": "4e année", r"5th year|fifth year": "5e année", r"3rd year|third year": "3e année",
}
_GLOSSARY = [(re.compile(rf"\b(?:{en})\b", re.I), fr) for en, fr in GLOSSARY.items()]


def french_keywords(text: str) -> str:
    """« How much is the grant for an internship in Germany? » → « bourse aide financière montant stage Allemagne »"""
    found = []
    for pattern, french in _GLOSSARY:
        if pattern.search(text) and french not in found:
            found.append(french)
    return " ".join(found)
