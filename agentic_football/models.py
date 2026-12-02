"""Model backends. Swap them per agent through the Python API.

Mirrors the AWS pattern:

    striker = Agent(model=OllamaModel("lfm3:latest"), system_prompt="...")

`OllamaModel` talks to a local Ollama daemon over its REST API using only the
standard library, applies a JSON-schema grammar, and enforces a hard timeout.
"""

from __future__ import annotations

import json
import random
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

from .commands import AgentCommand


class ModelTimeout(TimeoutError):
    """The model missed the decision budget."""


class ModelError(RuntimeError):
    """The model backend failed to return a usable response."""


DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "lfm3:latest"
DEFAULT_OPTIONS: dict[str, Any] = {"temperature": 0.0, "num_predict": 80}
OPTION_KEYS = ("temperature", "top_p", "num_predict", "seed", "num_ctx",
               "repeat_penalty", "frequency_penalty", "presence_penalty")


@runtime_checkable
class Model(Protocol):
    name: str

    def decide(self, system_prompt: str, user_prompt: str, *,
               schema: dict[str, Any], game_state: dict[str, Any] | None = None,
               timeout: float | None = None) -> str:
        """Return raw text containing one JSON command."""


def _clean_model_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    # Grab the first JSON object if a model adds chatter around it.
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return text


def _complete_json(text: str) -> bool:
    """True once the streamed text parses as a complete JSON object."""
    try:
        json.loads(text)
        return True
    except (ValueError, TypeError):
        return False


@dataclass
class OllamaModel:
    """An Ollama model chosen by name, with per-agent options and budget."""

    model: str = DEFAULT_MODEL
    host: str = DEFAULT_HOST
    options: dict[str, Any] | None = None
    think: bool = False
    keep_alive: str = "5m"
    timeout: float = 1.0
    # Explicit, API-configurable knobs. Any non-None value overrides `options`.
    temperature: float | None = None
    top_p: float | None = None
    num_predict: int | None = None
    seed: int | None = None
    num_ctx: int | None = None
    warm_timeout: float = 60.0

    def __post_init__(self) -> None:
        self.host = self.host.rstrip("/")
        if self.timeout <= 0:
            raise ValueError("model timeout must be greater than zero")
        self.options = dict(DEFAULT_OPTIONS)
        self.options.update(self._initial_options or {})
        for key in OPTION_KEYS:
            value = getattr(self, key, None)
            if value is not None:
                self.options[key] = value

    @property
    def name(self) -> str:
        return f"ollama/{self.model}"

    # Keep the constructor's `options` argument independent of the merged dict
    # we build in __post_init__, so repeated construction is idempotent.
    def __setattr__(self, key: str, value: Any) -> None:
        if key == "options" and hasattr(self, "_initial_options") is False:
            object.__setattr__(self, "_initial_options", value)
        object.__setattr__(self, key, value)

    def config(self) -> dict[str, Any]:
        """Public, JSON-friendly view of this model's settings."""
        return {
            "name": self.model,
            "host": self.host,
            "timeout": self.timeout,
            "temperature": self.options.get("temperature"),
            "top_p": self.options.get("top_p"),
            "num_predict": self.options.get("num_predict"),
            "seed": self.options.get("seed"),
            "num_ctx": self.options.get("num_ctx"),
            "think": self.think,
            "keep_alive": self.keep_alive,
            "warm_timeout": self.warm_timeout,
            "options": dict(self.options),
        }

    def set_options(self, **changes: Any) -> "OllamaModel":
        """Mutate options at runtime (temperature, timeout, budget, ...)."""
        allowed = set(OPTION_KEYS) | {"timeout", "host", "think", "keep_alive",
                                      "warm_timeout", "name"}
        for key, value in changes.items():
            if value is None or key not in allowed:
                continue
            if key == "name":
                self.model = str(value)
            elif key in OPTION_KEYS:
                self.options[key] = value
                setattr(self, key, value)
            else:
                setattr(self, key, value)
        if self.timeout <= 0:
            raise ValueError("model timeout must be greater than zero")
        return self

    def with_overrides(self, **changes: Any) -> "OllamaModel":
        """Return a copy with overrides — handy for per-agent model choice."""
        current = self.config()
        current.pop("options", None)
        current["model"] = current.pop("name")
        for key, value in changes.items():
            if value is None:
                continue
            current["model" if key == "name" else key] = value
        return OllamaModel(**current)

    def decide(self, system_prompt: str, user_prompt: str, *,
               schema: dict[str, Any], game_state: dict[str, Any] | None = None,
               timeout: float | None = None) -> str:
        try:
            return self._request(system_prompt, user_prompt, schema, timeout)
        except ModelError as exc:
            # Some Ollama builds reject union-heavy schemas with HTTP 500.
            # Retry once in plain JSON mode; AgentCommand.parse validates it.
            if "HTTP 500" in str(exc):
                return self._request(system_prompt, user_prompt, "json", timeout)
            raise

    def _request(self, system_prompt: str, user_prompt: str,
                 fmt: dict[str, Any] | str,
                 timeout: float | None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            # Streaming lets us stop generating as soon as the command is
            # complete — and cancels server-side work on a missed deadline.
            "stream": True,
            "format": fmt,
            "keep_alive": self.keep_alive,
            "options": dict(self.options),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if hasattr(self, "think"):
            payload["think"] = self.think
        deadline = float(timeout or self.timeout)
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        pieces: list[str] = []
        began = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=deadline) as response:
                while True:
                    line = response.readline()
                    if not line:
                        break
                    if time.perf_counter() - began > deadline:
                        raise ModelTimeout(f"{self.model} exceeded {deadline:.2f}s")
                    chunk = json.loads(line.decode("utf-8"))
                    pieces.append(chunk.get("message", {}).get("content", ""))
                    text = "".join(pieces)
                    if chunk.get("done"):
                        break
                    # Stop early once a complete JSON object has been emitted;
                    # constrained decoding can otherwise burn the whole budget.
                    if text.lstrip().startswith("{") and _complete_json(text):
                        break
        except (socket.timeout, TimeoutError) as exc:
            raise ModelTimeout(f"{self.model} exceeded {deadline:.2f}s") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise ModelError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ModelError(f"Ollama unreachable at {self.host}: {exc}") from exc
        text = "".join(pieces)
        if not text.strip():
            raise ModelError(f"Empty response from {self.model}")
        return _clean_model_text(text)

    def warm(self, timeout: float = 60.0) -> bool:
        """Load the model into memory before kickoff (first call is slow)."""
        payload = {"model": self.model, "prompt": "hi", "stream": False,
                   "options": {"num_predict": 1}}
        request = urllib.request.Request(
            f"{self.host}/api/generate", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        deadline = float(timeout or self.warm_timeout)
        try:
            with urllib.request.urlopen(request, timeout=deadline) as response:
                response.read()
            return True
        except (OSError, TimeoutError):
            return False

    @classmethod
    def list_available(cls, host: str = DEFAULT_HOST) -> list[dict[str, Any]]:
        request = urllib.request.Request(f"{host.rstrip('/')}/api/tags")
        with urllib.request.urlopen(request, timeout=3.0) as response:
            data = json.loads(response.read().decode("utf-8"))
        return [
            {"name": m["name"], "size": m.get("size", 0),
             "params": m.get("details", {}).get("parameter_size", "")}
            for m in data.get("models", [])
        ]

    @classmethod
    def choose(cls, prefer: str | None = None, host: str = DEFAULT_HOST,
               timeout: float = 1.0, **overrides: Any) -> "OllamaModel":
        """Pick the preferred installed model, else the smallest available.

        This is the API-level model selection you get on AWS with
        BedrockModel(model_id=...); here the catalogue is your local Ollama.
        """
        if prefer:
            return cls(model=prefer, host=host, timeout=timeout, **overrides)
        try:
            models = cls.list_available(host)
        except (OSError, TimeoutError, ValueError):
            return cls(host=host, timeout=timeout, **overrides)
        if not models:
            return cls(host=host, timeout=timeout, **overrides)
        names = [m["name"] for m in models]
        for candidate in (DEFAULT_MODEL, "qwen2.5:0.5b", "llama3.2:1b"):
            if candidate in names:
                return cls(model=candidate, host=host, timeout=timeout, **overrides)
        smallest = min(models, key=lambda m: m["size"])
        return cls(model=smallest["name"], host=host, timeout=timeout, **overrides)


@dataclass
class CallableModel:
    """Program a player entirely in Python (no LLM call).

        CallableModel(lambda view: AgentCommand(type="PRESS_BALL", rationale="..."))

    The callable receives the same compact state view an LLM would see.
    """

    fn: Callable[[dict[str, Any]], AgentCommand | dict[str, Any] | str]
    name: str = "python-callable"

    def decide(self, system_prompt: str, user_prompt: str, *,
               schema: dict[str, Any], game_state: dict[str, Any] | None = None,
               timeout: float | None = None) -> str:
        view = game_state if game_state is not None else json.loads(user_prompt)
        result = self.fn(view)
        if isinstance(result, AgentCommand):
            return result.to_json()
        if isinstance(result, dict):
            return json.dumps(result)
        return str(result)


@dataclass
class RandomModel:
    """Deterministic-enough dummy model for smoke tests and demos."""

    seed: int = 0
    name: str = "random"

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def decide(self, system_prompt: str, user_prompt: str, *,
               schema: dict[str, Any], game_state: dict[str, Any] | None = None,
               timeout: float | None = None) -> str:
        choice = self._rng.choices(
            ["PRESS_BALL", "MOVE_TO", "DRIBBLE", "PASS", "SHOOT", "IDLE"],
            weights=[35, 20, 15, 15, 5, 10], k=1,
        )[0]
        return AgentCommand(type=choice, rationale="random controller").to_json()


def model_name(model: Model) -> str:
    return getattr(model, "name", model.__class__.__name__)


def apply_model_overrides(model: Model, **changes: Any) -> Model:
    """Apply runtime overrides to an Ollama model; other models pass through."""
    if not isinstance(model, OllamaModel):
        return model
    name = changes.pop("name", None)
    if name:
        model.model = str(name)
    return model.set_options(**changes)
