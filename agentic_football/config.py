"""Layered configuration helpers.

Precedence (lowest to highest):

    library defaults  <  team file  <  config file  <  CLI flags  <  live API

Config files may be JSON or TOML and have three sections: ``match``, ``model``
and ``agent``. Unknown keys are ignored so files can carry notes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine import MatchConfig

try:  # Python 3.11+
    import tomllib as _tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    _tomllib = None  # type: ignore[assignment]

MATCH_KEYS = {
    "duration": "duration",
    "tick": "tick_interval",
    "budget": "decision_budget",
    "fps": "fps",
    "seed": "seed",
    "real_time": "real_time",
    "frame_every": "frame_every",
    "log": "log_path",
    "warm": "warm_models",
    "stagger": "stagger_away",
}

MODEL_KEYS = (
    "name", "host", "timeout", "temperature", "top_p", "num_predict",
    "seed", "num_ctx", "think", "keep_alive", "warm_timeout",
)

AGENT_KEYS = ("memory", "fast_rules", "fast_threshold")


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a JSON or TOML configuration file into a plain dict."""
    file = Path(path).expanduser().resolve()
    if not file.exists():
        raise FileNotFoundError(file)
    text = file.read_text(encoding="utf-8")
    if file.suffix.lower() == ".toml":
        if _tomllib is None:
            raise ValueError("TOML config needs Python 3.11+ (or 'tomli')")
        data = _tomllib.loads(text)
    elif file.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            data = json.loads(text)
        except ValueError:
            if _tomllib is None:
                raise
            data = _tomllib.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{file}: config must be a mapping")
    return data


def _clean(mapping: dict[str, Any] | None, keys: Any) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        return {}
    allowed = keys if isinstance(keys, (tuple, list, set)) else tuple(keys)
    return {k: v for k, v in mapping.items() if k in allowed and v is not None}


def match_config_from_mapping(section: dict[str, Any] | None) -> MatchConfig:
    """Build a MatchConfig from the ``match`` section of a config file."""
    values = _clean(section, MATCH_KEYS)
    kwargs = {MATCH_KEYS[key]: value for key, value in values.items()}
    return MatchConfig(**kwargs)


def model_kwargs_from_mapping(section: dict[str, Any] | None) -> dict[str, Any]:
    return _clean(section, MODEL_KEYS)


def agent_kwargs_from_mapping(section: dict[str, Any] | None) -> dict[str, Any]:
    return _clean(section, AGENT_KEYS)


def merge_layers(*layers: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Merge config layers, ignoring None values (later layers win)."""
    merged: dict[str, dict[str, Any]] = {"match": {}, "model": {}, "agent": {}}
    for layer in layers:
        if not layer:
            continue
        for section in merged:
            values = layer.get(section)
            if isinstance(values, dict):
                merged[section].update(
                    {k: v for k, v in values.items() if v is not None})
    return merged


def settings_from_args(args: Any) -> dict[str, dict[str, Any]]:
    """Extract explicitly supplied CLI flags (None means 'not supplied')."""
    match = {
        "duration": getattr(args, "duration", None),
        "tick": getattr(args, "tick", None),
        "budget": getattr(args, "budget", None),
        "fps": getattr(args, "fps", None),
        "seed": getattr(args, "seed", None),
        "speed": getattr(args, "speed", None),
        "log": getattr(args, "log", None),
        "warm": getattr(args, "warm", None),
        "stagger": getattr(args, "stagger", None),
    }
    if getattr(args, "no_real_time", False):
        match["real_time"] = False
    model = {
        "name": getattr(args, "model", None),
        "host": getattr(args, "ollama_host", None),
        "timeout": getattr(args, "timeout", None),
        "temperature": getattr(args, "temperature", None),
        "top_p": getattr(args, "top_p", None),
        "num_predict": getattr(args, "num_predict", None),
        "seed": getattr(args, "model_seed", None),
        "num_ctx": getattr(args, "num_ctx", None),
        "think": getattr(args, "think", None),
        "keep_alive": getattr(args, "keep_alive", None),
        "warm_timeout": getattr(args, "warm_timeout", None),
    }
    agent = {
        "memory": getattr(args, "memory", None),
        "fast_rules": getattr(args, "fast_rules", None),
        "fast_threshold": getattr(args, "fast_threshold", None),
    }
    return {"match": {k: v for k, v in match.items() if v is not None},
            "model": {k: v for k, v in model.items() if v is not None},
            "agent": {k: v for k, v in agent.items() if v is not None}}
