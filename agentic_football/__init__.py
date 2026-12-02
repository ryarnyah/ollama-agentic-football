"""Ollama Agentic Football — local LLM agents playing a physics-driven 5v5 match.

Quickstart::

    from agentic_football import Agent, OllamaModel, AgentCommand

    striker = Agent(
        model=OllamaModel("lfm3:latest", timeout=1.0),
        system_prompt="You press high and shoot when the lane is open.",
    )
    command = striker.structured_output(AgentCommand, game_state)
"""

from .agent import Agent, AgentMemory, PromptContext, contextual_prompt
from .commands import AgentCommand, CommandType, validate_command
from .config import load_config, match_config_from_mapping, settings_from_args
from .engine import Match, MatchConfig
from .models import (
    DEFAULT_HOST,
    CallableModel,
    Model,
    ModelError,
    ModelTimeout,
    OllamaModel,
    RandomModel,
)


def list_models(host: str = DEFAULT_HOST) -> list[str]:
    """Names of locally installed Ollama models, for API-level model choice."""
    return [m["name"] for m in OllamaModel.list_available(host)]
from .rules import fast_decide
from .state import BallState, GameState, PlayerState
from .team import PlayerConfig, Team, formation_slots, parse_formation

__version__ = "0.1.0"
__all__ = [
    "Agent", "AgentCommand", "AgentMemory", "BallState", "CallableModel",
    "PromptContext", "contextual_prompt",
    "CommandType", "GameState", "PlayerState", "Match", "MatchConfig", "Model",
    "ModelError", "ModelTimeout",
    "OllamaModel", "PlayerConfig", "RandomModel", "Team", "fast_decide",
    "formation_slots", "list_models", "load_config",
    "match_config_from_mapping", "parse_formation", "settings_from_args",
    "validate_command", "__version__",
]
