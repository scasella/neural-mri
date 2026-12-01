"""Resolve one offline v2 tier and keep artifacts tied to its actual backbone."""

import json
from pathlib import Path

import yaml
from huggingface_hub import try_to_load_from_cache


def cached_weights(model):
    for filename in ("model.safetensors", "model.safetensors.index.json"):
        found = try_to_load_from_cache(model, filename)
        if isinstance(found, str):
            if filename.endswith(".index.json"):
                files = set(json.loads(Path(found).read_text())["weight_map"].values())
                return all((Path(found).parent / shard).is_file() for shard in files)
            return True
    return False


def read_config(path):
    src = Path(path).resolve()
    cfg = yaml.safe_load(src.read_text())
    fallback = cfg.get("fallback_model")
    if fallback and not cached_weights(cfg["model"]) and cached_weights(fallback):
        cfg["model"] = fallback
        cfg["name"] += "_fallback"
        cfg["legacy"] = ""
    cfg["config_file"] = src.name
    cfg["out"] = Path(__file__).resolve().parents[3] / "artifacts" / cfg["name"]
    return cfg
