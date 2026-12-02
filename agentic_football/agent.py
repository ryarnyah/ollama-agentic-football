"""The programmable player-agent API (AWS Strands-shaped)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .commands import AgentCommand
from .models import DEFAULT_HOST, Model, OllamaModel
from .state import GameState

OUTPUT_RULES = """OUTPUT CONTRACT — reply with ONLY one JSON object matching the schema.
- Read "situation" first: with the ball use PASS/SHOOT/DRIBBLE; without it chase/mark.
- type: exactly one enum value.
- target: [x, y] in metres (x -52.5..52.5, y -34..34) or null.
- target_player_id: a teammate id such as H3, only for PASS.
- power: 0..1. rationale: at most 8 short words.
No markdown, no extra keys, no explanation."""


@dataclass
class AgentMemory:
    """Lightweight cross-tick memory (the AgentCore Memory analogue)."""

    max_items: int = 6
    items: list[str] = field(default_factory=list)

    def remember(self, note: str) -> None:
        note = " ".join(str(note).split())[:100]
        if note:
            self.items.append(note)
            del self.items[:-self.max_items]

    def render(self) -> list[str]:
        return list(self.items)

    def clear(self) -> None:
        self.items.clear()


class Agent:
    """One autonomous player.

    >>> agent = Agent(model=OllamaModel("lfm3:latest"),
    ...               system_prompt="You are the striker. Press high.")
    >>> command = agent.structured_output(AgentCommand, game_state)
    """

    def __init__(self, model: Model | None = None, system_prompt: str = "", *,
                 name: str = "", role: str = "", player_id: str | None = None,
                 tools: Sequence[Callable[[dict[str, Any]], Any]] = (),
                 memory: AgentMemory | None = None) -> None:
        self.model: Model = model or OllamaModel.choose(host=DEFAULT_HOST)
        self.system_prompt = system_prompt.strip()
        self.name = name
        self.role = role
        self.player_id = player_id
        self.tools = list(tools)
        self.memory = memory or AgentMemory()

    def bind(self, player_id: str, role: str, name: str = "") -> "Agent":
        self.player_id = player_id
        self.role = role
        self.name = name or player_id
        return self

    def set_model(self, model: Model) -> "Agent":
        """Swap the model at runtime — same API as choosing a Bedrock model."""
        self.model = model
        return self

    def _view(self, game_state: GameState | dict[str, Any]) -> dict[str, Any]:
        if isinstance(game_state, GameState):
            if self.player_id is None:
                raise ValueError("Agent must be bound to a player id to decide")
            return game_state.view_for(self.player_id)
        return dict(game_state)

    def _run_tools(self, view: dict[str, Any]) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for tool in self.tools:
            try:
                results[getattr(tool, "__name__", type(tool).__name__)] = tool(view)
            except Exception as exc:  # a broken tool must not kill the tick
                results[getattr(tool, "__name__", "tool")] = f"error: {exc}"
        return results

    def structured_output(self, output_type: type[AgentCommand] = AgentCommand,
                          game_state: GameState | dict[str, Any] | None = None) -> AgentCommand:
        """Call the model with a tight prompt and return a validated command."""
        view = self._view(game_state or {})
        tool_results = self._run_tools(view)
        if tool_results:
            view = {**view, "analysis": tool_results}
        notes = self.memory.render()
        if notes:
            view = {**view, "recent_notes": notes}
        user_prompt = json.dumps(view, separators=(",", ":"), ensure_ascii=False)
        system_prompt = f"{self.system_prompt}\n{OUTPUT_RULES}"
        schema = getattr(output_type, "json_schema", lambda: AgentCommand.json_schema())()
        raw = self.model.decide(system_prompt, user_prompt, schema=schema,
                                game_state=view,
                                timeout=getattr(self.model, "timeout", None))
        command = AgentCommand.parse(raw)
        self.memory.remember(f"{command.type.value}: {command.rationale}")
        return command

    # Strands-friendly alias.
    async def astructured_output(self, *args: Any, **kwargs: Any) -> AgentCommand:
        """Async alias; inference itself is blocking and run in a thread by Match."""
        return self.structured_output(*args, **kwargs)

    def __repr__(self) -> str:
        return f"Agent({self.name or self.player_id}, model={self.model.name})"
