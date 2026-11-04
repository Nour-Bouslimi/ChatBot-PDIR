"""Appel au LLM de réponse, local (Ollama) ou Claude, selon config.yaml.

    generate(system, user) -> str

config.yaml :
    llm.provider : ollama | claude
    llm.model    : ex. qwen3:8b (ollama) ou claude-opus-5-5 (claude)

Pour Claude : `pip install anthropic` et la clé dans la variable d'environnement ANTHROPIC_API_KEY.
"""
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG = Path("config.yaml")


@lru_cache(maxsize=1)
def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["llm"]


def _generate_ollama(system: str, user: str, cfg: dict) -> str:
    import ollama

    # qwen3 : pas de raisonnement, réponse plus rapide (les autres modèles refusent ce paramètre)
    think = {"think": False} if cfg["model"].startswith("qwen3") else {}
    resp = ollama.chat(
        model=cfg["model"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        options={"temperature": cfg.get("temperature", 0.1)},
        **think,
    )
    return resp["message"]["content"].strip()


def _generate_claude(system: str, user: str, cfg: dict) -> str:
    import anthropic  # importé seulement si provider = claude

    client = anthropic.Anthropic()  # lit ANTHROPIC_API_KEY
    # Pas de `temperature` : refusée par les modèles Claude actuels
    resp = client.messages.create(
        model=cfg["model"],
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "low"},  # question-réponse courte : peu de réflexion suffit
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude a refusé de répondre à cette requête")
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def generate(system: str, user: str, model: str | None = None) -> str:
    """`model` remplace llm.model de config.yaml (ex. pour comparer plusieurs modèles)."""
    cfg = {**_config(), "model": model} if model else _config()
    if cfg["provider"] == "ollama":
        return _generate_ollama(system, user, cfg)
    if cfg["provider"] == "claude":
        return _generate_claude(system, user, cfg)
    raise ValueError(f"llm.provider inconnu dans config.yaml : {cfg['provider']}")
