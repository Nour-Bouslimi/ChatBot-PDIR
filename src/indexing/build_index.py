"""Construction de l'index vectoriel à partir de data/processed/chunks.jsonl.

Pour chaque chunk : calcul de l'embedding avec bge-m3 (Ollama), puis stockage dans ChromaDB
(dossier vectorstore/) avec ses métadonnées (public, thème, page, url…) pour filtrer et citer.

L'index est entièrement reconstruit à chaque lancement (résultat reproductible).

Usage :
    python -m src.indexing.build_index
"""
import json
import shutil
import sys
import time
from pathlib import Path

import chromadb
import ollama
import yaml

CONFIG = Path("config.yaml")
CHUNKS = Path("data/processed/chunks.jsonl")
COLLECTION = "pdir"
BATCH = 32

# Champs du chunk conservés comme métadonnées Chroma (le texte est stocké à part)
META_KEYS = ["source_id", "public", "theme", "page", "url", "date", "title", "section",
             "pays", "annee", "niveau", "specialite"]


def reset_store(path: Path) -> None:
    """Vide entièrement le dossier de l'index (sauf .gitkeep).
    client.delete_collection() laisse sur le disque le dossier de vecteurs de l'ancienne
    collection : sans ce nettoyage, ces restes s'accumulent à chaque reconstruction."""
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        if item.name == ".gitkeep":
            continue
        try:
            shutil.rmtree(item) if item.is_dir() else item.unlink()
        except PermissionError:
            sys.exit(f"✗ Impossible de supprimer {item} : fichier ouvert ailleurs "
                     "(SQLite Viewer, notebook…). Fermez-le puis relancez.")


def to_metadata(chunk: dict) -> dict:
    # Chroma n'accepte que str/int/float/bool : les valeurs vides sont omises
    return {k: chunk[k] for k in META_KEYS if chunk.get(k) not in (None, "")}

#cette fct embed() appelle l'API Ollama pour calculer les embeddings des textes, en utilisant le modèle spécifié dans le fichier de configuration.
# Elle retourne une liste d'embeddings (listes de floats) correspondant aux textes fournis.
def embed(texts: list[str], model: str) -> list[list[float]]:
    return ollama.embed(model=model, input=texts)["embeddings"]

#cette fct main() lit les chunks depuis le fichier JSONL, puis crée ou réinitialise la collection ChromaDB.
# Elle parcourt les chunks par lots, calcule les embeddings et les ajoute à la collection avec leurs métadonnées.
# À la fin, elle affiche le nombre de chunks indexés et le temps écoulé.
def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    model = cfg["embeddings"]["model"]
    chunks = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines()]

    reset_store(Path(cfg["paths"]["vectorstore"]))   # repart d'un index vide
    client = chromadb.PersistentClient(path=cfg["paths"]["vectorstore"])
    collection = client.create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine", "embedding_model": model},
    )

    start = time.time()
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embed([c["text"] for c in batch], model),
            metadatas=[to_metadata(c) for c in batch],
        )
        done = min(i + BATCH, len(chunks))
        print(f"\r  {done}/{len(chunks)} chunks indexés", end="", flush=True)

    print(f"\n✓ {collection.count()} chunks dans '{COLLECTION}' ({cfg['paths']['vectorstore']}/) "
          f"en {time.time() - start:.0f} s avec {model}")


if __name__ == "__main__":
    main()
