"""Team, player configuration and formation helpers."""

from __future__ import annotations

import runpy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .agent import Agent, AgentMemory
from .models import Model, OllamaModel, model_name
from .state import AWAY, HALF_LENGTH, HALF_WIDTH, HOME

ROLE_PROMPTS = {
    "GK": "You are the goalkeeper. Guard the goal, stay inside your box, claim loose balls and distribute to a defender.",
    "DEF": "You are a defender. Mark dangerous opponents, intercept passes and clear the ball from danger. Stay compact.",
    "MID": "You are a midfielder. Keep possession, find passing lanes, support the attack and track back when the ball is lost.",
    "STR": "You are a striker. Run beyond the defence, press the ball when lost and shoot when a lane opens.",
}

# Normalised home positions, attacking +x. GK first, then outfield.
FORMATIONS: dict[str, list[tuple[str, float, float]]] = {
    "4-3-2": [("GK", -0.94, 0.0), ("DEF", -0.45, -0.48),
              ("DEF", -0.45, 0.48), ("MID", 0.12, 0.0), ("STR", 0.55, 0.0)],
    "4-2-3": [("GK", -0.94, 0.0), ("DEF", -0.55, -0.3),
              ("DEF", -0.55, 0.3), ("MID", 0.05, -0.35), ("STR", 0.45, 0.35)],
    "4-4-1": [("GK", -0.94, 0.0), ("DEF", -0.5, -0.5),
              ("DEF", -0.5, 0.5), ("MID", -0.05, 0.0), ("STR", 0.55, 0.0)],
}


@dataclass
class PlayerConfig:
    role: str
    number: int = 0
    name: str = ""
    system_prompt: str = ""
    model: Model | None = None
    tools: Sequence[Callable[[dict[str, Any]], Any]] = ()
    memory: AgentMemory | None = None
    fast_rules: bool = False

    def build_agent(self, team: "Team") -> Agent:
        prompt = self.system_prompt or ROLE_PROMPTS.get(self.role, ROLE_PROMPTS["MID"])
        if team.tactics:
            prompt = f"{prompt} Team tactic: {team.tactics}"
        prompt = f"You are {self.name or self.role} of {team.name} ({team.side} team). {prompt}"
        return Agent(
            model=self.model or team.model or OllamaModel.choose(),
            system_prompt=prompt,
            name=self.name or f"{self.role}{self.number}",
            role=self.role,
            player_id=self.id,
            tools=self.tools,
            memory=self.memory or AgentMemory(),
        )

    @property
    def id(self) -> str:
        prefix = "H" if self._side != AWAY else "A"
        return f"{prefix}{self.number}"

    _side: str = field(default=HOME, repr=False)


@dataclass
class Team:
    """A squad of five programmable agents."""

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

    def __post_init__(self) -> None:
        if self.side not in (HOME, AWAY):
            raise ValueError("side must be 'home' or 'away'")
        if not self.players:
            self.players = self._default_players()
        for index, player in enumerate(self.players):
            player.number = player.number if player.number else index
            player._side = self.side
        self.short = self.short or "".join(
            word[0] for word in self.name.split()[:2]
        ).upper()[:3]

    def _default_players(self) -> list[PlayerConfig]:
        slots = FORMATIONS.get(self.formation, FORMATIONS["4-3-2"])
        return [PlayerConfig(role=role, number=i,
                             name=f"{role} {i}") for i, (role, _, _) in enumerate(slots)]

    def bind(self, side: str | None = None) -> "Team":
        """Assign ids and build agents (called by Match)."""
        if side is not None:
            if side not in (HOME, AWAY):
                raise ValueError("side must be 'home' or 'away'")
            self.side = side
        for index, player in enumerate(self.players):
            player.number = index
            player._side = self.side
        self.agents = {p.id: p.build_agent(self) for p in self.players}
        return self

    def start_positions(self) -> dict[str, tuple[float, float]]:
        slots = FORMATIONS.get(self.formation, FORMATIONS["4-3-2"])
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
