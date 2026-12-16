"""Appel au LLM de réponse, local (Ollama) ou Claude, selon config.yaml.

    generate(system, user) -> str
    generate_stream(system, user) -> morceaux de texte au fur et à mesure (pour l'interface)

config.yaml :
    llm.provider   : ollama | claude
    llm.model      : ex. qwen3:8b (ollama) ou claude-opus-5-5 (claude)
    llm.keep_alive : Ollama, durée pendant laquelle le modèle reste chargé après une réponse
                     (-1 = toujours). Par défaut Ollama le décharge après 5 min : la question
                     suivante attend alors le rechargement (plusieurs dizaines de secondes).

Pour Claude : `pip install anthropic` et la clé dans la variable d'environnement ANTHROPIC_API_KEY.
"""
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG = Path("config.yaml")


@lru_cache(maxsize=1)
def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["llm"]


def _stream_ollama(system: str, user: str, cfg: dict) -> Iterator[str]:
    import ollama

    # qwen3 : pas de raisonnement, réponse plus rapide (les autres modèles refusent ce paramètre)
    think = {"think": False} if cfg["model"].startswith("qwen3") else {}
    keep_alive = {"keep_alive": cfg["keep_alive"]} if "keep_alive" in cfg else {}
    for part in ollama.chat(
        model=cfg["model"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        options={"temperature": cfg.get("temperature", 0.1)},
        stream=True,
        **think,
        **keep_alive,
    ):
        yield part["message"]["content"]


def _stream_claude(system: str, user: str, cfg: dict) -> Iterator[str]:
    import anthropic  # importé seulement si provider = claude

    client = anthropic.Anthropic()  # lit ANTHROPIC_API_KEY
    # Pas de `temperature` : refusée par les modèles Claude actuels
    with client.messages.stream(
        model=cfg["model"],
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "low"},  # question-réponse courte : peu de réflexion suffit
    ) as stream:
        yield from stream.text_stream
        if stream.get_final_message().stop_reason == "refusal":
            raise RuntimeError("Claude a refusé de répondre à cette requête")


def generate_stream(system: str, user: str, model: str | None = None) -> Iterator[str]:
    """Réponse morceau par morceau : l'interface peut afficher les premiers mots sans attendre la fin.
    `model` remplace llm.model de config.yaml (ex. pour comparer plusieurs modèles)."""
    cfg = {**_config(), "model": model} if model else _config()
    if cfg["provider"] == "ollama":
        return _stream_ollama(system, user, cfg)
    if cfg["provider"] == "claude":
        return _stream_claude(system, user, cfg)
    raise ValueError(f"llm.provider inconnu dans config.yaml : {cfg['provider']}")


def generate(system: str, user: str, model: str | None = None) -> str:
    """Réponse complète (même appel que generate_stream, attendu jusqu'au bout)."""
    return "".join(generate_stream(system, user, model)).strip()
