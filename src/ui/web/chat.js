// Chatbot : bouton flottant, fenêtre de chat, choix de la situation puis questions.

const SITUATIONS = {
  entrant: {
    choix: "🎓 Je viens étudier à Polytech Dijon",
    titre: "Arrivée à Polytech Dijon",
    accueil: "Bienvenue ! Posez-moi vos questions sur l'admission, le visa, le logement, les frais d'inscription ou votre arrivée à Dijon.\n\n"
      + "*You can also ask your questions in English.*",
  },
  sortant: {
    choix: "🌍 Je pars à l'étranger (stage ou semestre)",
    titre: "Départ à l'étranger",
    accueil: "Très bien ! Posez-moi vos questions sur les stages et semestres à l'étranger, les bourses, les universités partenaires ou l'assurance.\n\n"
      + "*You can also ask your questions in English.*",
  },
};
const BIENVENUE = "Bonjour 👋 Je suis l'assistant des Relations Internationales de Polytech Dijon. "
  + "Pour chercher dans les bons documents, dites-moi d'abord votre situation :";
// Textes autour d'une réponse, dans la langue de la réponse (result.language, voir src/rag/language.py)
const TEXTES = {
  fr: { sources: "Sources", consultes: "Documents consultés", voir: "Voir la source", reponse: "Réponse : " },
  en: { sources: "Sources", consultes: "Documents consulted", voir: "See source", reponse: "Answer: " },
};
const ERREUR_CONNEXION = "Je n'arrive pas à joindre le chatbot. Vérifiez qu'il est bien lancé, puis réessayez.";
const ATTENTE_LONGUE = 90;   // secondes : au-delà, le modèle est sans doute en cours de chargement

const chatbot = document.querySelector(".chatbot");
const lanceur = document.getElementById("lanceur");
const fenetre = document.getElementById("fenetre");
const invitation = document.getElementById("invitation");
const situation = document.getElementById("situation");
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

/* ------------------------------------------------------------- ouverture et fermeture */

function ouvrir() {
  invitation.hidden = true;
  lanceur.classList.remove("nouveau");
  fenetre.hidden = false;
  chatbot.classList.add("ouvert");
  lanceur.setAttribute("aria-expanded", "true");
  lanceur.setAttribute("aria-label", "Fermer l'assistant");
  if (!messages.children.length) demarrer();
  else focusConversation();
}

function fermer() {
  fenetre.hidden = true;
  chatbot.classList.remove("ouvert");
  lanceur.setAttribute("aria-expanded", "false");
  lanceur.setAttribute("aria-label", "Ouvrir l'assistant des Relations Internationales");
  lanceur.focus();
}

/** Sur téléphone, sélectionner le champ ouvrirait le clavier et cacherait les messages. */
function focusConversation() {
  const cible = publicChoisi ? champ : messages.querySelector(".choix-rapides button");
  if (cible && matchMedia("(pointer: fine)").matches) cible.focus();
}

/* ------------------------------------------------------------- effacer la discussion (bouton ↻) */

const confirmation = document.getElementById("confirmation");
const recommencer = document.getElementById("recommencer");

/** Demande confirmation seulement s'il y a quelque chose à perdre (au moins une question posée). */
function demanderEffacement() {
  if (!messages.querySelector(".etudiant")) {
    demarrer();
    return;
  }
  confirmation.hidden = false;
  document.getElementById("annuler-effacer").focus();   // le choix sans risque par défaut
}

function fermerConfirmation(effacer) {
  confirmation.hidden = true;
  if (effacer) demarrer();
  else recommencer.focus();
}

/* ------------------------------------------------------------- choix de la situation */

/** Nouvelle conversation : message d'accueil et deux boutons de réponse rapide. */
function demarrer() {
  enCours?.abort();
  publicChoisi = null;
  situation.textContent = "Relations Internationales";
  champ.value = "";
  champ.disabled = envoyer.disabled = true;
  champ.placeholder = "Choisissez d'abord votre situation";

  const maintenant = new Date().toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
  messages.replaceChildren();
  creer("p", messages, `Aujourd'hui ${maintenant}`).className = "date";
  ajouterMessage("bot").textContent = BIENVENUE;
  const choix = creer("div", messages);
  choix.className = "choix-rapides";
  for (const [valeur, s] of Object.entries(SITUATIONS)) {
    const bouton = creer("button", choix, s.choix);
    bouton.type = "button";
    bouton.addEventListener("click", () => choisirSituation(valeur, choix));
  }
  focusConversation();
}

function choisirSituation(valeur, choix) {
  publicChoisi = valeur;
  choix.remove();
  ajouterMessage("etudiant").textContent = SITUATIONS[valeur].choix;
  afficherMarkdown(ajouterMessage("bot"), SITUATIONS[valeur].accueil);
  situation.textContent = SITUATIONS[valeur].titre;
  champ.disabled = envoyer.disabled = false;
  champ.placeholder = "Écrivez votre question…";
  messages.scrollTop = messages.scrollHeight;
  focusConversation();
}

/* ------------------------------------------------------------- messages */

function ajouterMessage(auteur) {
  const bulle = document.createElement("div");
  bulle.className = `message ${auteur}`;
  messages.append(bulle);
  return bulle;
}

/** Liste des documents sous la réponse. Les numéros [1], [2]… du texte mènent à la ligne correspondante. */
function afficherSources(bulle, sources, textes) {
  if (!sources.length) return;
  const numerotees = sources[0].number !== null;
  numeroReponse += 1;

  if (numerotees) lierCitations(bulle, new Set(sources.map((s) => s.number)), textes.voir);

  const bloc = creer("section", bulle);
  bloc.className = "sources";
  creer("h2", bloc, numerotees ? textes.sources : textes.consultes);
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
function lierCitations(bulle, numeros, voir) {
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
      bouton.setAttribute("aria-label", `${voir} ${morceau}`);
      bouton.addEventListener("click", () => {
        const li = document.getElementById(prefixe + morceau);
        li.focus({ preventScroll: true });
        li.scrollIntoView({ block: "center", behavior: "smooth" });
      });
      return bouton;
    }));
  }
}

/** Exécute `modifier`, puis reste en bas du chat, sauf si l'étudiant est remonté lire plus haut. */
function enSuivantLeBas(modifier) {
  const enBas = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 80;
  modifier();
  if (enBas) messages.scrollTop = messages.scrollHeight;
}

/** Trois points animés, le temps écoulé et un mot d'explication ; renvoie la fonction qui les retire. */
function afficherAttente(bulle) {
  const debut = Date.now();
  bulle.classList.add("attente");
  const ligne = creer("p", bulle);
  const points = creer("span", ligne);
  points.className = "points";
  points.setAttribute("aria-hidden", "true");
  for (let i = 0; i < 3; i++) creer("i", points);
  ligne.append("Je cherche dans les documents… ");
  const compteur = creer("span", ligne);
  compteur.className = "compteur";
  const detail = creer("p", bulle, "La réponse met en général une à deux minutes à arriver.");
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

function modeArreter(actif) {
  envoyer.classList.toggle("arreter", actif);
  envoyer.setAttribute("aria-label", actif ? "Arrêter la réponse" : "Envoyer");
}

async function poser(question) {
  const controle = new AbortController();
  enCours = controle;
  modeArreter(true);
  annonce.textContent = "Recherche en cours.";

  ajouterMessage("etudiant").textContent = question;
  const bulle = ajouterMessage("bot");
  const finAttente = afficherAttente(bulle);
  messages.scrollTop = messages.scrollHeight;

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
          const langue = evenement.result.language === "en" ? "en" : "fr";
          const textes = TEXTES[langue];
          bulle.lang = langue;   // lecteurs d'écran : prononciation anglaise pour une réponse en anglais
          annonce.textContent = textes.reponse + bulle.textContent;
          afficherSources(bulle, evenement.result.sources, textes);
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
      if (bulle.isConnected) {   // sinon : « nouvelle conversation », la bulle a déjà disparu
        if (!texte) bulle.replaceChildren();
        creer("p", bulle, "Réponse arrêtée.").className = "detail";
        annonce.textContent = "Réponse arrêtée.";
      }
    } else {
      console.error(erreur);
      echec(ERREUR_CONNEXION);
    }
  } finally {
    if (enCours === controle) {
      enCours = null;
      modeArreter(false);
    }
  }
}

/* ------------------------------------------------------------- saisie */

function ajusterChamp() {
  champ.style.height = "auto";
  champ.style.height = `${champ.scrollHeight}px`;   // hauteur maximale dans style.css
}

function envoyerQuestion() {
  const question = champ.value.trim();
  if (!question || enCours || !publicChoisi) return;
  champ.value = "";
  ajusterChamp();
  poser(question);
}

lanceur.addEventListener("click", () => (fenetre.hidden ? ouvrir() : fermer()));
document.getElementById("fermer").addEventListener("click", fermer);
recommencer.addEventListener("click", demanderEffacement);
document.getElementById("annuler-effacer").addEventListener("click", () => fermerConfirmation(false));
document.getElementById("confirmer-effacer").addEventListener("click", () => fermerConfirmation(true));
confirmation.addEventListener("click", (e) => {
  if (e.target === confirmation) fermerConfirmation(false);   // clic à côté de la carte = annuler
});
document.getElementById("ouvrir-invitation").addEventListener("click", ouvrir);
document.getElementById("fermer-invitation").addEventListener("click", () => { invitation.hidden = true; });
fenetre.addEventListener("keydown", (e) => {
  if (!confirmation.hidden) {
    if (e.key === "Escape") fermerConfirmation(false);
    if (e.key === "Tab") {   // le clavier reste dans la confirmation tant qu'elle est ouverte
      const [premier, dernier] = confirmation.querySelectorAll("button");
      if (e.shiftKey && document.activeElement === premier) { e.preventDefault(); dernier.focus(); }
      else if (!e.shiftKey && document.activeElement === dernier) { e.preventDefault(); premier.focus(); }
    }
    return;
  }
  if (e.key === "Escape") fermer();
});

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
  if (enCours) enCours.abort();   // pendant une réponse, le bouton sert à l'arrêter
  else envoyerQuestion();
});

// Petite bulle d'invitation à côté du bouton, peu après l'arrivée sur la page
setTimeout(() => { if (fenetre.hidden) invitation.hidden = false; }, 1500);
