"""Shared: config loading + LLM client factory (Langfuse v4)."""

import os
import yaml
from pathlib import Path
from openai import OpenAI
from langfuse import Langfuse

CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def _resolve(val: str) -> str:
    if isinstance(val, str) and val.startswith("${") and val.endswith("}"):
        return os.environ.get(val[2:-1], "")
    return val if isinstance(val, str) else (val or "")


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def get_provider(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    name = cfg["active_provider"]
    p = cfg["providers"][name].copy()
    p["api_key"] = _resolve(p["api_key"])
    p["name"] = name
    return p


def get_client(cfg: dict | None = None) -> OpenAI:
    """OpenAI-compatible client — works with LM Studio, Ollama, OpenAI, etc."""
    p = get_provider(cfg)
    kwargs = {"api_key": p["api_key"]}
    if p.get("base_url"):
        kwargs["base_url"] = p["base_url"]
    return OpenAI(**kwargs)


def get_model(cfg: dict | None = None) -> str:
    return get_provider(cfg)["model"]


def get_langfuse(cfg: dict | None = None) -> Langfuse:
    cfg = cfg or load_config()
    lf = cfg["langfuse"]
    return Langfuse(
        public_key=_resolve(lf["public_key"]),
        secret_key=_resolve(lf["secret_key"]),
        host=lf["base_url"],
    )
