// Interface du chatbot : choix de la situation, puis conversation.

const SITUATIONS = {
  entrant: {
    titre: "🎓 Je viens étudier à Polytech Dijon",
    accueil: "Bienvenue ! Posez-moi vos questions sur l'admission, le visa, le logement, les frais d'inscription ou votre arrivée à Dijon.",
  },
  sortant: {
    titre: "🌍 Je pars à l'étranger",
    accueil: "Bonjour ! Posez-moi vos questions sur les stages et semestres à l'étranger, les bourses, les universités partenaires ou l'assurance.",
  },
};
const ERREUR_CONNEXION = "Je n'arrive pas à joindre le chatbot. Vérifiez qu'il est bien lancé, puis réessayez.";
const ATTENTE_LONGUE = 90;   // secondes : au-delà, le modèle est sans doute en cours de chargement

const accueil = document.getElementById("accueil");
const conversation = document.getElementById("conversation");
const situationChoisie = document.getElementById("situation-choisie");
const messages = document.getElementById("messages");
const annonce = document.getElementById("annonce");
const saisie = document.getElementById("saisie");
const champ = document.getElementById("question");
const envoyer = document.getElementById("envoyer");

// Valeur envoyée à l'API (champ « public » de /ask/stream) : "entrant" ou "sortant"
let publicChoisi = null;
// Réponse en cours (AbortController), ou null. Une seule à la fois : le LLM local ne traite qu'une question.
let enCours = null;
// Compte les réponses avec sources, pour donner un identifiant unique à chaque ligne de source
let numeroReponse = 0;

/* ------------------------------------------------------------- choix de la situation */

function choisirSituation(valeur) {
  if (valeur !== publicChoisi) {   // autre situation : nouvelle conversation
    publicChoisi = valeur;
    messages.replaceChildren();
    ajouterMessage("bot").textContent = SITUATIONS[valeur].accueil;
  }
  situationChoisie.textContent = SITUATIONS[valeur].titre;
  accueil.hidden = true;
  conversation.hidden = false;
  // Sur téléphone, sélectionner le champ ouvrirait le clavier et cacherait le message d'accueil
  (matchMedia("(pointer: fine)").matches ? champ : situationChoisie).focus();
}

function revenirAccueil() {
  enCours?.abort();
  conversation.hidden = true;
  accueil.hidden = false;
  accueil.querySelector(`[data-public="${publicChoisi}"]`).focus();
}

/* ------------------------------------------------------------- messages */

function ajouterMessage(auteur) {
  const bulle = document.createElement("div");
  bulle.className = `message ${auteur}`;
  messages.append(bulle);
  return bulle;
}

/** Liste des documents sous la réponse. Les numéros [1], [2]… du texte mènent à la ligne correspondante. */
function afficherSources(bulle, sources) {
  if (!sources.length) return;
  const numerotees = sources[0].number !== null;
  numeroReponse += 1;

  if (numerotees) lierCitations(bulle, new Set(sources.map((s) => s.number)));

  const bloc = creer("section", bulle);
  bloc.className = "sources";
  creer("h2", bloc, numerotees ? "Sources" : "Documents consultés");
  const liste = creer("ul", bloc);
  for (const source of sources) {
    const li = creer("li", liste);
    if (numerotees) {
      li.id = `source-${numeroReponse}-${source.number}`;
      li.tabIndex = -1;
      creer("span", li, `[${source.number}] `).className = "numero";
    }
    const texte = creer("span", li);
    const titre = source.title + (source.page ? `, p. ${source.page}` : "");
    if (/^https?:\/\//.test(source.url ?? "")) lien(texte, source.url, titre);
    else texte.textContent = titre;
  }
}

/** Remplace chaque [n] du texte par un bouton qui montre la source n. */
function lierCitations(bulle, numeros) {
  const textes = [];
  const parcours = document.createTreeWalker(bulle, NodeFilter.SHOW_TEXT);
  while (parcours.nextNode()) textes.push(parcours.currentNode);

  const prefixe = `source-${numeroReponse}-`;
  for (const noeud of textes) {
    const morceaux = noeud.data.split(/\[(\d+)\]/);   // texte, numéro, texte, numéro, texte…
    if (morceaux.length === 1) continue;
    noeud.replaceWith(...morceaux.map((morceau, i) => {
      if (i % 2 === 0) return morceau;
      if (!numeros.has(Number(morceau))) return `[${morceau}]`;
      const bouton = creer("button", null, `[${morceau}]`);
      bouton.type = "button";
      bouton.className = "citation";
      bouton.setAttribute("aria-label", `Voir la source ${morceau}`);
      bouton.addEventListener("click", () => {
        const li = document.getElementById(prefixe + morceau);
        li.focus({ preventScroll: true });
        li.scrollIntoView({ block: "center" });
      });
      return bouton;
    }));
  }
}

/** Exécute `modifier`, puis reste en bas de page, sauf si l'étudiant est remonté lire plus haut. */
function enSuivantLeBas(modifier) {
  const page = document.documentElement;
  const enBas = page.scrollHeight - page.scrollTop - page.clientHeight < 80;
  modifier();
  if (enBas) page.scrollTop = page.scrollHeight;
}

/** Affiche « Je cherche… » avec le temps écoulé ; renvoie la fonction qui arrête le compteur. */
function afficherAttente(bulle) {
  const debut = Date.now();
  bulle.classList.add("attente");
  const ligne = creer("p", bulle, "Je cherche dans les documents… ");
  const compteur = creer("span", ligne);
  const detail = creer("p", bulle, "La réponse met en général environ une minute à arriver.");
  detail.className = "detail";
  const minuteur = setInterval(() => {
    const secondes = Math.round((Date.now() - debut) / 1000);
    compteur.textContent = `${secondes} s`;
    if (secondes >= ATTENTE_LONGUE) {
      detail.textContent = "C'est plus long que d'habitude : la première question après un démarrage peut prendre 3 minutes.";
    }
  }, 1000);
  return () => {
    clearInterval(minuteur);
    bulle.classList.remove("attente");
  };
}

/* ------------------------------------------------------------- appel à l'API */

/** Événements de /ask/stream, un par ligne JSON (voir src/api/main.py). */
async function* evenements(question, signal) {
  const reponse = await fetch("ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, public: publicChoisi }),
    signal,
  });
  if (!reponse.ok) throw new Error(`HTTP ${reponse.status}`);

  const lecteur = reponse.body.pipeThrough(new TextDecoderStream()).getReader();
  let reste = "";
  while (true) {
    const { value, done } = await lecteur.read();
    if (done) return;
    const lignes = (reste + value).split("\n");
    reste = lignes.pop();   // ligne pas encore complète
    for (const ligne of lignes) yield JSON.parse(ligne);
  }
}

async function poser(question) {
  const controle = new AbortController();
  enCours = controle;
  envoyer.textContent = "Arrêter";
  annonce.textContent = "Recherche en cours.";

  ajouterMessage("etudiant").textContent = question;
  const bulle = ajouterMessage("bot");
  const finAttente = afficherAttente(bulle);
  document.documentElement.scrollTop = document.documentElement.scrollHeight;

  let texte = "";
  let termine = false;
  const echec = (message) => {
    enSuivantLeBas(() => {
      if (!texte) bulle.replaceChildren();
      creer("p", bulle, message).className = "erreur";
    });
    annonce.textContent = message;
    if (!champ.value) champ.value = question;   // pour réessayer sans tout retaper
    ajusterChamp();
  };

  try {
    for await (const evenement of evenements(question, controle.signal)) {
      finAttente();
      if (evenement.event === "token") {
        texte += evenement.text;
        enSuivantLeBas(() => afficherMarkdown(bulle, texte));
      } else if (evenement.event === "done") {
        termine = true;
        enSuivantLeBas(() => {
          afficherMarkdown(bulle, evenement.result.answer);   // le texte final fait foi
          annonce.textContent = `Réponse : ${bulle.textContent}`;
          afficherSources(bulle, evenement.result.sources);
        });
      } else if (evenement.event === "error") {
        termine = true;
        echec(evenement.message);
      }
    }
    if (!termine) throw new Error("réponse interrompue");
  } catch (erreur) {
    finAttente();
    if (controle.signal.aborted) {
      if (!texte) bulle.replaceChildren();
      creer("p", bulle, "Réponse arrêtée.").className = "detail";
      annonce.textContent = "Réponse arrêtée.";
    } else {
      console.error(erreur);
      echec(ERREUR_CONNEXION);
    }
  } finally {
    if (enCours === controle) {
      enCours = null;
      envoyer.textContent = "Envoyer";
    }
  }
}

/* ------------------------------------------------------------- saisie */

function ajusterChamp() {
  champ.style.height = "auto";
  champ.style.height = `${champ.scrollHeight + 4}px`;   // + bordures ; hauteur maximale dans style.css
}

function envoyerQuestion() {
  const question = champ.value.trim();
  if (!question || enCours) return;
  champ.value = "";
  ajusterChamp();
  poser(question);
}

for (const carte of accueil.querySelectorAll("[data-public]")) {
  carte.addEventListener("click", () => choisirSituation(carte.dataset.public));
}
document.getElementById("changer").addEventListener("click", revenirAccueil);

champ.addEventListener("input", ajusterChamp);
champ.addEventListener("keydown", (e) => {
  // Entrée envoie, Maj+Entrée va à la ligne (isComposing : Entrée valide un accent ou un caractère composé)
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    envoyerQuestion();
  }
});
saisie.addEventListener("submit", (e) => {
  e.preventDefault();
  if (enCours) enCours.abort();   // le bouton affiche « Arrêter »
  else envoyerQuestion();
});
