// Affiche le Markdown simple produit par le chatbot : paragraphes, titres, listes, tableaux,
// **gras**, *italique*, liens et adresses mail.
// Tout passe par textContent (jamais innerHTML) : du HTML écrit par le LLM s'affiche comme du texte.

const LISTE = /^(\s*)([-*•]|\d+[.)])\s+(.*)$/;
const EN_LIGNE = new RegExp([
  /\*\*(.+?)\*\*/,                                  // 1 : gras
  /\*([^*\s](?:[^*]*[^*\s])?)\*/,                   // 2 : italique
  /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/,           // 3, 4 : [texte](lien)
  /(https?:\/\/[^\s<>()[\]]*[^\s<>()[\].,;:!?»"'*])/, // 5 : lien seul, sans la ponctuation finale
  /([\w.+-]+@[\w-]+(?:\.[\w-]+)+)/,                 // 6 : adresse mail
].map((r) => r.source).join("|"), "g");

function creer(balise, parent, texte) {
  const el = document.createElement(balise);
  if (texte !== undefined) el.textContent = texte;
  parent?.append(el);
  return el;
}

function lien(parent, adresse, texte) {
  const a = creer("a", parent, texte);
  a.href = adresse;
  if (!adresse.startsWith("mailto:")) {
    a.target = "_blank";
    a.rel = "noopener noreferrer";
  }
}

function enLigne(parent, texte) {
  let fin = 0;
  for (const m of texte.matchAll(EN_LIGNE)) {
    parent.append(texte.slice(fin, m.index));
    if (m[1]) enLigne(creer("strong", parent), m[1]);
    else if (m[2]) enLigne(creer("em", parent), m[2]);
    else if (m[3]) lien(parent, m[4], m[3]);
    else if (m[5]) lien(parent, m[5], m[5]);
    else lien(parent, `mailto:${m[6]}`, m[6]);
    fin = m.index + m[0].length;
  }
  parent.append(texte.slice(fin));
}

function tableau(parent, lignes) {
  const cadre = creer("div", parent);   // défile horizontalement si le tableau est trop large
  cadre.className = "tableau";
  cadre.tabIndex = 0;
  const table = creer("table", cadre);
  lignes.forEach((ligne, i) => {
    if (/^[\s|:-]+$/.test(ligne)) return;   // ligne de séparation |---|---|
    const tr = creer("tr", table);
    for (const cellule of ligne.trim().replace(/^\||\|$/g, "").split("|")) {
      enLigne(creer(i === 0 ? "th" : "td", tr), cellule.trim());
    }
  });
}

/** Remplace le contenu de `cible` par le Markdown `texte` mis en forme. */
function afficherMarkdown(cible, texte) {
  const racine = document.createDocumentFragment();
  // Espaces insécables : « 1 350 € » ou « 7 septembre 2026 » ne sont jamais coupés en fin de ligne
  texte = texte.replace(/(\d) (?=\d{3}(?!\d))/g, "$1\u202f").replace(/(\d) (€|\$|%|euros?\b)/g, "$1\u00a0$2");
  const lignes = texte.split("\n");
  let listes = [];        // listes ouvertes, de la moins à la plus décalée : {decalage, el}
  let paragraphe = null;

  for (let i = 0; i < lignes.length; i++) {
    const ligne = lignes[i];
    const puce = ligne.match(LISTE);

    if (!ligne.trim()) {
      paragraphe = null;
    } else if (puce) {
      const decalage = puce[1].length;
      const numerotee = /\d/.test(puce[2]);
      while (listes.length && listes.at(-1).decalage > decalage) listes.pop();
      // même décalage mais autre type (puces puis numéros) : nouvelle liste
      if (listes.at(-1)?.decalage === decalage && (listes.at(-1).el.tagName === "OL") !== numerotee) listes.pop();
      if (!listes.length || listes.at(-1).decalage < decalage) {
        const parent = listes.at(-1)?.el.lastElementChild ?? racine;
        const el = creer(numerotee ? "ol" : "ul", parent);
        if (numerotee) el.start = parseInt(puce[2], 10);
        listes.push({ decalage, el });
      }
      enLigne(creer("li", listes.at(-1).el), puce[3]);
      paragraphe = null;
    } else if (listes.length && /^\s/.test(ligne)) {
      // ligne décalée sous une puce : suite de cette puce
      const li = listes.at(-1).el.lastElementChild;
      creer("br", li);
      enLigne(li, ligne.trim());
    } else if (ligne.trim().startsWith("|")) {
      const debut = i;
      while (lignes[i + 1]?.trim().startsWith("|")) i++;
      tableau(racine, lignes.slice(debut, i + 1));
      listes = [];
      paragraphe = null;
    } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(ligne)) {
      listes = [];
      paragraphe = null;
    } else {
      listes = [];
      const titre = ligne.match(/^#{1,6}\s+(.*)$/);
      if (titre) {
        enLigne(creer("strong", creer("p", racine)), titre[1].replaceAll("**", ""));
        paragraphe = null;
        continue;
      }
      if (paragraphe) creer("br", paragraphe);
      else paragraphe = creer("p", racine);
      enLigne(paragraphe, ligne.trim());
    }
  }
  cible.replaceChildren(racine);
}
