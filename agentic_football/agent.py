"""The programmable player-agent API (AWS Strands-shaped)."""

from __future__ import annotations

import json
import math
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
class PromptContext:
    """Which live facts the dynamic prompt includes (tunable per agent)."""

    include_positions: bool = True
    include_stats: bool = True
    include_score: bool = True
    include_time: bool = True
    include_coach: bool = True
    shoot_range: float = 40.0
    max_nearby: int = 2

    def config(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def _distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    return float(math.hypot(a.get("x", 0) - b.get("x", 0),
                            a.get("y", 0) - b.get("y", 0)))


def contextual_prompt(view: dict[str, Any], role: str,
                      context: PromptContext | None = None) -> str:
    """Rebuild tactical instructions from the live state every tick.

    The prompt is derived from the current player, every player's position,
    the ball, score, game time, team id and team statistics. Role identity
    still comes from the prompt/system prompt, never from a command field.
    """
    ctx = context or PromptContext()
    me = view["you"]
    ball = view["ball"]
    mates = view.get("mates", [])
    opponents = view.get("opp", [])
    players = view.get("players", mates + opponents)
    lines = [
        f"YOU: {view.get('current_player', me['id'])} {role} "
        f"team {view.get('team_id', me['team'])} at ({me['x']},{me['y']}) "
        f"dir {me['attack_dir']:+d}."
    ]
    if ctx.include_time:
        lines.append(f"GAME: {view.get('game_time', 0)}s played/"
                     f"{view.get('clock', 0)}s left, {view.get('phase', 'play')}.")
    if ctx.include_score:
        score = view.get("score", {})
        lines.append(f"SCORE: us {score.get('us', 0)} them {score.get('them', 0)}.")
    lines.append(
        f"BALL: ({ball['x']},{ball['y']}) v({ball['vx']},{ball['vy']}) "
        f"owner {ball['owner']} dist {_distance(me, ball):.1f}m."
    )
    if ctx.include_positions:
        closest = min(players, key=lambda p: _distance(p, ball)) if players else me
        near_mate = sorted(mates, key=lambda p: _distance(p, me))[:ctx.max_nearby]
        near_opp = sorted(opponents, key=lambda p: _distance(p, me))[:ctx.max_nearby]
        mate_text = ",".join(f"{p['id']}:{_distance(p, me):.0f}m" for p in near_mate)
        opp_text = ",".join(f"{p['id']}:{_distance(p, me):.0f}m" for p in near_opp)
        lines.append(
            f"POSITIONS: on ball {closest.get('id')} {_distance(closest, ball):.0f}m; "
            f"mates {mate_text or 'none'}; opp {opp_text or 'none'}."
        )
    if ctx.include_stats:
        stats = view.get("stats", {}) or {}
        lines.append(
            f"STATS: shots {stats.get('shots', 0)} passes {stats.get('passes', 0)} "
            f"poss {stats.get('possession', 0)}s timeouts {stats.get('timeouts', 0)}."
        )

    goal_distance = abs(me["attack_dir"] * 52.5 - me["x"])
    if me["ball"]:
        if goal_distance <= ctx.shoot_range:
            lines.append("SHOOT NOW — you are in range; target the goal.")
        else:
            lines.append("Advance with the ball or pass to an advanced teammate.")
        if (view.get("stats", {}).get("shots", 0) or 0) == 0:
            lines.append("We have not shot yet: look for the first attempt.")
    elif ball["owner"] is None:
        lines.append("Loose ball: SPRINT to it, or PRESS_BALL / INTERCEPT.")
    elif ball["owner"] in {m["id"] for m in mates}:
        lines.append("Our ball: support, offer a passing lane, hold shape.")
    else:
        lines.append("Opponent has the ball: press, mark or tackle.")
    if ctx.include_coach and view.get("coach"):
        lines.append(f"Coach hint (interpret, may ignore): {view['coach']}")
    if view.get("tactics"):
        lines.append(f"Team tactics: {view['tactics']}")
    if me["sta"] < 0.5:
        lines.append("Low stamina: conserve energy unless the ball is close.")
    score = view.get("score", {})
    if score.get("them", 0) > score.get("us", 0):
        lines.append("Behind: commit more players forward.")
    elif score.get("us", 0) > score.get("them", 0):
        lines.append("Ahead: stay compact and keep the ball.")
    return " ".join(lines)


@dataclass
class AgentMemory:
    """Lightweight cross-tick memory (the AgentCore Memory analogue).

    ``max_items=0`` or ``enabled=False`` turns memory off entirely. Notes are
    injected into the prompt as ``recent_notes`` when memory is enabled.
    """

    max_items: int = 6
    enabled: bool = True
    items: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_items < 0:
            raise ValueError("memory max_items must be >= 0")
        self.trim()

    def remember(self, note: str) -> None:
        if not self.enabled or self.max_items == 0:
            return
        note = " ".join(str(note).split())[:100]
        if note:
            self.items.append(note)
            self.trim()

    def trim(self) -> None:
        if self.max_items == 0:
            self.items.clear()
        else:
            del self.items[:-self.max_items]

    def render(self) -> list[str]:
        if not self.enabled or self.max_items == 0:
            return []
        return list(self.items)

    def configure(self, *, max_items: int | None = None,
                  enabled: bool | None = None) -> "AgentMemory":
        if max_items is not None:
            if max_items < 0:
                raise ValueError("memory max_items must be >= 0")
            self.max_items = max_items
        if enabled is not None:
            self.enabled = enabled
        if self.max_items == 0:
            self.enabled = False
        self.trim()
        return self

    def clear(self) -> None:
        self.items.clear()

    def config(self) -> dict[str, Any]:
        return {"max_items": self.max_items, "enabled": self.enabled,
                "items": len(self.items)}


class Agent:
    """One autonomous player.

    >>> agent = Agent(model=OllamaModel("lfm3:latest"),
    ...               system_prompt="You are the striker. Press high.")
    >>> command = agent.structured_output(AgentCommand, game_state)
    """

    def __init__(self, model: Model | None = None, debug_mode: bool = False,
                 system_prompt: str | Callable[[dict[str, Any]], str] = "", *,
                 name: str = "", role: str = "", player_id: str | None = None,
                 tools: Sequence[Callable[[dict[str, Any]], Any]] = (),
                 memory: AgentMemory | None = None,
                 prompt_fn: Callable[[dict[str, Any]], str] | None = None,
                 prompt_context: PromptContext | None = None) -> None:
        self.debug_mode = debug_mode
        self.model: Model = model or OllamaModel.choose(host=DEFAULT_HOST)
        # system_prompt may be a string (static) or a callable(view) -> str.
        # A callable IS the dynamic prompt: it is rebuilt on every decision.
        self.system_prompt: str | Callable[[dict[str, Any]], str] = (
            system_prompt.strip() if isinstance(system_prompt, str)
            else system_prompt
        )
        self.name = name
        self.role = role
        self.player_id = player_id
        self.tools = list(tools)
        self.memory = memory or AgentMemory()
        self.prompt_fn = prompt_fn
        self.prompt_context = prompt_context or PromptContext()
        self.tactics = ""
        self.last_prompt = ""
        self._last_tick: int | None = None

    def bind(self, player_id: str, role: str, name: str = "") -> "Agent":
        self.player_id = player_id
        self.role = role
        self.name = name or player_id
        return self

    def set_model(self, model: Model) -> "Agent":
        """Swap the model at runtime — same API as choosing a Bedrock model."""
        self.model = model
        return self

    def set_memory(self, memory: AgentMemory | None) -> "Agent":
        """Configure or disable cross-tick memory for this player."""
        self.memory = memory or AgentMemory(enabled=False)
        return self

    def set_tactics(self, tactics: str) -> "Agent":
        """Update tactics between ticks (the AWS human-guidance channel)."""
        self.tactics = " ".join(str(tactics).split())[:240]
        return self

    def set_prompt_fn(self, fn: Callable[[dict[str, Any]], str] | None) -> "Agent":
        """Install an extra dynamic context builder (per-agent tuning)."""
        self.prompt_fn = fn
        return self

    def set_tick(self, tick: int) -> "Agent":
        """Record the decision tick (used by debug logs and replay files)."""
        self._last_tick = tick
        return self

    def set_system_prompt(self, prompt: str | Callable[[dict[str, Any]], str]
                          ) -> "Agent":
        """Replace the (possibly dynamic) system prompt at runtime."""
        self.system_prompt = prompt.strip() if isinstance(prompt, str) else prompt
        return self

    def system_prompt_for(self, view: dict[str, Any]) -> str:
        """Resolve the system prompt for this tick."""
        prompt = self.system_prompt
        if callable(prompt):
            try:
                text = str(prompt(view))
            except Exception as exc:  # a broken prompt function must not kill the tick
                text = f"system prompt error: {type(exc).__name__}: {exc}"
        else:
            text = str(prompt)
        if self.tactics:
            text += f"\nCurrent team tactics: {self.tactics}"
        return text.strip()

    def build_prompt(self, view: dict[str, Any]) -> str:
        """Extra dynamic context. A callable ``system_prompt`` already is one."""
        if self.prompt_fn is not None:
            return self.prompt_fn(view)
        if callable(self.system_prompt):
            return ""  # the system prompt itself is the dynamic prompt
        return contextual_prompt(view, self.role, self.prompt_context)

    def config(self) -> dict[str, Any]:
        """Public view of this agent's runtime settings."""
        return {
            "name": self.name,
            "role": self.role,
            "player_id": self.player_id,
            "system_prompt": (self.system_prompt if isinstance(self.system_prompt, str)
                              else f"<callable:{getattr(self.system_prompt, '__name__',
                                                       type(self.system_prompt).__name__)}>"),
            "tools": [getattr(t, "__name__", type(t).__name__) for t in self.tools],
            "prompt_fn": (getattr(self.prompt_fn, "__name__", type(self.prompt_fn).__name__)
                          if self.prompt_fn else None),
            "prompt_context": self.prompt_context.config(),
            "tactics": self.tactics,
            "memory": self.memory.config(),
            "model": self.model.config() if hasattr(self.model, "config") else {
                "name": self.model.name,
            },
        }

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
        if self.tactics:
            view = {**view, "tactics": self.tactics}
        tool_results = self._run_tools(view)
        if tool_results:
            view = {**view, "analysis": tool_results}
        notes = self.memory.render()
        if notes:
            view = {**view, "recent_notes": notes}
        user_prompt = json.dumps(view, separators=(",", ":"), ensure_ascii=False)
        # Debug logging: log prompt/response if debug_mode enabled
        if self.debug_mode:
            # json is already imported at module level (line 5)
            # Log prompt and response for debugging this player to per-player log file
            import os
            log_dir = os.path.join(os.path.dirname(__file__), "..", "debug_logs")
            os.makedirs(log_dir, exist_ok=True)
            log_file = os.path.join(log_dir, f"{self.player_id or 'unknown'}.log")
            with open(log_file, "a") as f:
                f.write(f"=== Tick {getattr(self, '_last_tick', '?')} ===\n")
                f.write(f"PROMPT: {user_prompt[:500]}{'...' if len(user_prompt) > 500 else ''}\n")
                # Note: response will be logged after model decision
        system_prompt = self.system_prompt_for(view)
        dynamic = self.build_prompt(view)
        self.last_prompt = dynamic or (system_prompt if callable(self.system_prompt)
                                       else "")
        if dynamic:
            system_prompt += "\n" + dynamic
        system_prompt += "\n" + OUTPUT_RULES
        schema = getattr(output_type, "json_schema", lambda: AgentCommand.json_schema())()
        raw = self.model.decide(system_prompt, user_prompt, schema=schema,
                                game_state=view,
                                timeout=getattr(self.model, "timeout", None))
        command = AgentCommand.parse(raw)
        # Log response in debug mode
        if self.debug_mode:
            import os
            log_dir = os.path.join(os.path.dirname(__file__), "..", "debug_logs")
            log_file = os.path.join(log_dir, f"{self.player_id or 'unknown'}.log")
            with open(log_file, "a") as f:
                f.write(f"RESPONSE: {raw}\n")
                f.write(f"PARSED: {command.type.value} - {command.rationale}\n")
        self.memory.remember(f"{command.type.value}: {command.rationale}")
        return command

    # Strands-friendly alias.
    async def astructured_output(self, *args: Any, **kwargs: Any) -> AgentCommand:
        """Async alias; inference itself is blocking and run in a thread by Match."""
        return self.structured_output(*args, **kwargs)

    def __repr__(self) -> str:
        return f"Agent({self.name or self.player_id}, model={self.model.name})"
