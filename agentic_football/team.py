"""Team, player configuration and formation helpers."""

from __future__ import annotations

import runpy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .agent import Agent, AgentMemory, PromptContext
from .models import Model, OllamaModel, model_name
from .state import AWAY, HALF_LENGTH, HALF_WIDTH, HOME

ROLE_PROMPTS = {
    "GK": "You are the goalkeeper. Guard the goal, stay inside your box, claim loose balls and distribute to a defender.",
    "DEF": "You are a defender. Mark dangerous opponents, intercept passes and clear the ball from danger. Stay compact.",
    "MID": "You are a midfielder. Keep possession, find passing lanes, support the attack and track back when the ball is lost.",
    "STR": "You are a striker. Run beyond the defence, press the ball when lost and shoot when a lane opens.",
}

# 5-a-side formation: GK + four outfielders. A name like "1-1-2" means
# 1 defender, 1 midfielder, 2 strikers. Legacy 11-a-side-looking names from
# the first release are kept as aliases for the default 2-1-1 shape.
LEGACY_FORMATIONS = {"4-3-2": (2, 1, 1), "4-2-3": (2, 1, 1),
                     "4-4-1": (2, 1, 1)}
LINE_X = {
    2: (-0.35, 0.45),
    3: (-0.45, 0.10, 0.55),
    4: (-0.55, -0.25, 0.15, 0.55),
}
LINE_ROLES = {
    2: ("DEF", "STR"),
    3: ("DEF", "MID", "STR"),
    4: ("DEF", "DEF", "MID", "STR"),
}


def parse_formation(name: str) -> tuple[int, ...]:
    """Parse a 5-a-side formation such as ``1-1-2`` or ``2-2``."""
    text = str(name).strip().replace(" ", "")
    if text in LEGACY_FORMATIONS:
        return LEGACY_FORMATIONS[text]
    parts = text.split("-")
    if not (2 <= len(parts) <= 4) or not all(part.isdigit() for part in parts):
        raise ValueError(
            f"invalid formation {name!r}: use e.g. '1-1-2', '2-1-1', '1-2-1'")
    counts = tuple(int(part) for part in parts)
    if any(count < 0 for count in counts) or sum(counts) != 4:
        raise ValueError(
            f"formation {name!r} must describe exactly 4 outfielders (GK + 4)")
    return counts


def formation_slots(name: str) -> list[tuple[str, float, float]]:
    """Normalised (role, x, y) slots with the goalkeeper first."""
    counts = parse_formation(name)
    slots: list[tuple[str, float, float]] = [("GK", -0.94, 0.0)]
    xs, roles = LINE_X[len(counts)], LINE_ROLES[len(counts)]
    for x, role, count in zip(xs, roles, counts):
        for index in range(count):
            y = 0.0 if count == 1 else -0.55 + 1.1 * index / (count - 1)
            slots.append((role, x, y))
    return slots


FORMATIONS: dict[str, list[tuple[str, float, float]]] = {
    name: formation_slots(name) for name in LEGACY_FORMATIONS
}


@dataclass
class PlayerConfig:
    role: str
    debug_mode: bool = False
    number: int = 0
    name: str = ""
    system_prompt: str | Callable[[dict[str, Any]], str] = ""
    model: Model | None = None
    tools: Sequence[Callable[[dict[str, Any]], Any]] = ()
    memory: AgentMemory | None = None
    fast_rules: bool = False
    fast_threshold: float | None = None
    prompt_fn: Callable[[dict[str, Any]], str] | None = None
    prompt_context: PromptContext | None = None

    def build_agent(self, team: "Team", debug_log: bool = False) -> Agent:
        raw_prompt = self.system_prompt or ROLE_PROMPTS.get(self.role, ROLE_PROMPTS["MID"])
        if callable(raw_prompt):
            # A callable system prompt is evaluated on every decision tick.
            base_fn, prefix = raw_prompt, (
                f"You are {self.name or self.role} of {team.name} "
                f"({team.side} team).")
            prompt: str | Callable[[dict[str, Any]], str] = (
                lambda view, fn=base_fn, lead=prefix: f"{lead} {fn(view)}"
            )
        else:
            prompt = raw_prompt
            if team.tactics:
                prompt = f"{prompt} Team tactic: {team.tactics}"
            prompt = (
                f"You are {self.name or self.role} of {team.name} "
                f"({team.side} team). {prompt}"
            )
        return Agent(
            model=self.model or team.model or OllamaModel.choose(),
            system_prompt=prompt,
            name=self.name or f"{self.role}{self.number}",
            role=self.role,
            player_id=self.id,
            tools=self.tools,
            memory=self.memory or AgentMemory(),
            prompt_fn=self.prompt_fn or team.prompt_fn,
            prompt_context=self.prompt_context or team.prompt_context,
            debug_mode=self.debug_mode or debug_log,
        )

    @property
    def id(self) -> str:
        prefix = "H" if self._side != AWAY else "A"
        return f"{prefix}{self.number}"

    _side: str = field(default=HOME, repr=False)


@dataclass
class Team:
    """A squad of five programmable agents."""

    debug_mode: bool = False
    name: str = "The Eleven"
    color: str = "#e63946"
    short: str = "TE"
    side: str = HOME
    formation: str = "4-3-2"
    model: Model | None = None
    tactics: str = ""
    coach_message: str = ""
    players: list[PlayerConfig] = field(default_factory=list)
    agents: dict[str, Agent] = field(default_factory=dict, repr=False)
    fast_threshold: float = 0.0
    prompt_fn: Callable[[dict[str, Any]], str] | None = None
    prompt_context: PromptContext | None = None

    def __post_init__(self) -> None:
        if self.side not in (HOME, AWAY):
            raise ValueError("side must be 'home' or 'away'")
        parse_formation(self.formation)  # fail early with a useful message
        if not 0.0 <= self.fast_threshold <= 1.0:
            raise ValueError("fast_threshold must be between 0 and 1")
        if not self.players:
            self.players = self._default_players()
        for index, player in enumerate(self.players):
            player.number = player.number if player.number else index
            player._side = self.side
        self.short = self.short or "".join(
            word[0] for word in self.name.split()[:2]
        ).upper()[:3]

    def _default_players(self) -> list[PlayerConfig]:
        slots = formation_slots(self.formation)
        return [PlayerConfig(role=role, number=i,
                             name=f"{role} {i}") for i, (role, _, _) in enumerate(slots)]

    def bind(self, side: str | None = None, debug_log: bool = False) -> "Team":
        """Assign ids and build agents (called by Match)."""
        if side is not None:
            if side not in (HOME, AWAY):
                raise ValueError("side must be 'home' or 'away'")
            self.side = side
        for index, player in enumerate(self.players):
            player.number = index
            player._side = self.side
        self.agents = {p.id: p.build_agent(self, debug_log=debug_log) for p in self.players}
        return self

    def start_positions(self) -> dict[str, tuple[float, float]]:
        slots = formation_slots(self.formation)
        direction = 1 if self.side == HOME else -1
        positions: dict[str, tuple[float, float]] = {}
        for player, (_, nx, ny) in zip(self.players, slots):
            positions[player.id] = (
                direction * nx * HALF_LENGTH * 0.88,
                ny * HALF_WIDTH * 0.82,
            )
        return positions

    def models(self) -> dict[str, str]:
        return {p.id: model_name(p.model or self.model or OllamaModel.choose())
                for p in self.players}

    def meta(self, score: int = 0) -> dict[str, Any]:
        return {"name": self.name, "color": self.color, "short": self.short,
                "formation": self.formation, "tactics": self.tactics,
                "score": score}

    @classmethod
    def from_file(cls, path: str | Path) -> "Team":
        """Load a team defined in a Python file.

        The file must define `team = Team(...)` or a `build_team()` callable.
        This is how you 'ship' agents the same way participants ship code.
        """
        path = Path(path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        namespace = runpy.run_path(str(path))
        team = namespace.get("team") or namespace.get("TEAM")
        if team is None:
            builder = namespace.get("build_team")
            if callable(builder):
                team = builder()
        if not isinstance(team, Team):
            raise ValueError(f"{path} does not define a Team (or build_team())")
        return team
