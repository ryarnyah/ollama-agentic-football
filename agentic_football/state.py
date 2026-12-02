"""Compact, immutable-by-convention game state shared by the engine and agents.

Coordinates are metres on a standard 105 x 68 pitch. Home attacks +x, away
attacks -x. Everything the LLM sees is rounded to one decimal to keep prompts
small and the 1-second decision budget achievable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HALF_LENGTH = PITCH_LENGTH / 2.0
HALF_WIDTH = PITCH_WIDTH / 2.0
GOAL_HALF_WIDTH = 3.66
PENALTY_BOX_LENGTH = 16.5
PENALTY_BOX_WIDTH = 20.16
GOAL_BOX_LENGTH = 5.5
GOAL_BOX_WIDTH = 9.16

HOME = "home"
AWAY = "away"
ATTACK_DIR = {HOME: 1, AWAY: -1}


def _r(value: float, digits: int = 1) -> float:
    return round(float(value), digits)


@dataclass
class BallState:
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0])
    vel: list[float] = field(default_factory=lambda: [0.0, 0.0])
    owner: str | None = None
    last_touch: str | None = None

    def brief(self) -> dict[str, Any]:
        return {
            "x": _r(self.pos[0]),
            "y": _r(self.pos[1]),
            "vx": _r(self.vel[0]),
            "vy": _r(self.vel[1]),
            "owner": self.owner,
        }


@dataclass
class PlayerState:
    id: str
    team: str
    number: int
    role: str
    pos: list[float]
    vel: list[float]
    stamina: float = 1.0
    facing: float = 0.0
    has_ball: bool = False
    command: str = "IDLE"
    rationale: str = ""
    last_latency: float = 0.0
    timed_out: bool = False

    def brief(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "x": _r(self.pos[0]),
            "y": _r(self.pos[1]),
            "vx": _r(self.vel[0]),
            "vy": _r(self.vel[1]),
            "sta": _r(self.stamina, 2),
            "ball": self.has_ball,
        }


@dataclass
class GameState:
    """Snapshot handed to every agent on a decision tick."""

    t: float = 0.0
    duration: float = 120.0
    tick: int = 0
    home_score: int = 0
    away_score: int = 0
    phase: str = "kickoff"
    players: dict[str, PlayerState] = field(default_factory=dict)
    ball: BallState = field(default_factory=BallState)
    coach: dict[str, str] = field(default_factory=lambda: {HOME: "", AWAY: ""})
    tactics: dict[str, str] = field(default_factory=lambda: {HOME: "", AWAY: ""})
    stats: dict[str, Any] = field(default_factory=dict)

    def team_players(self, team: str) -> list[PlayerState]:
        return [p for p in self.players.values() if p.team == team]

    def other_team(self, team: str) -> str:
        return AWAY if team == HOME else HOME

    def view_for(self, player_id: str) -> dict[str, Any]:
        """Agent-specific, token-efficient view of the world."""
        me = self.players[player_id]
        mates = [p.brief()
                 for p in self.team_players(me.team) if p.id != player_id]
        opponents = [p.brief() for p in self.team_players(self.other_team(me.team))]
        if me.has_ball:
            situation = "you have the ball: PASS, SHOOT or DRIBBLE"
        elif self.ball.owner is None:
            situation = "ball is loose: PRESS_BALL or INTERCEPT"
        elif self.ball.owner in {p.id for p in self.team_players(me.team)}:
            situation = "teammate has the ball: MARK or MOVE_TO into space"
        else:
            situation = "opponent has the ball: PRESS_BALL, MARK or TACKLE"
        return {
            "you": {
                **me.brief(),
                "team": me.team,
                "team_id": me.team,
                "attack_dir": ATTACK_DIR[me.team],
            },
            "current_player": player_id,
            "game_time": _r(self.t, 1),
            "team_id": me.team,
            "situation": situation,
            "ball": self.ball.brief(),
            "players": [p.brief() for p in self.players.values()],
            "mates": mates,
            "opp": opponents,
            "stats": self.stats.get(me.team, {}),
            "team_stats": self.stats,
            "score": {"us": self.home_score if me.team == HOME else self.away_score,
                      "them": self.away_score if me.team == HOME else self.home_score},
            "clock": _r(max(0.0, self.duration - self.t)),
            "tick": self.tick,
            "phase": self.phase,
            "coach": self.coach.get(me.team, ""),
            "tactics": self.tactics.get(me.team, ""),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": _r(self.t, 2),
            "tick": self.tick,
            "score": [self.home_score, self.away_score],
            "phase": self.phase,
            "ball": self.ball.brief(),
            "players": [p.brief() for p in self.players.values()],
            "coach": dict(self.coach),
        }
