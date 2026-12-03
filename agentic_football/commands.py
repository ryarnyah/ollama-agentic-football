"""Structured command contract + the AWS-style validation control layer.

The JSON schema below is intentionally flat (no $defs / $ref): Ollama applies it
as a constrained-decoding grammar, and flat enums are the most portable shape
across local models.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .state import (
    ATTACK_DIR,
    HALF_LENGTH,
    HALF_WIDTH,
    GOAL_HALF_WIDTH,
    GameState,
    HOME,
)

COMMAND_TYPES = [
    "MOVE_TO", "SPRINT", "PASS", "SHOOT", "DRIBBLE", "PRESS_BALL",
    "MARK", "INTERCEPT", "TACKLE", "CLEAR", "IDLE", "GK_DISTRIBUTE",
]
ROLE_CHOICES = ["GK", "DEF", "MID", "STR"]

COMMAND_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "type": {"type": "string", "enum": COMMAND_TYPES},
        "target_player_id": {"type": ["string", "null"]},
        "target": {"type": ["array", "null"], "items": {"type": "number"},
                   "minItems": 2, "maxItems": 2},
        "power": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string", "maxLength": 90},
    },
    "required": ["type", "rationale"],
}

_ALIASES = {
    "BALL": "PRESS_BALL", "CHASE": "PRESS_BALL", "RUN": "MOVE_TO",
    "POSSESSION": "DRIBBLE", "GOALKEEPER_DISTRIBUTE": "GK_DISTRIBUTE",
    "THROW": "GK_DISTRIBUTE", "SLIDE_TACKLE": "TACKLE",
    "LONG_BALL": "CLEAR", "HOLD": "IDLE",
}


class CommandType(str, Enum):
    MOVE_TO = "MOVE_TO"
    SPRINT = "SPRINT"
    PASS = "PASS"
    SHOOT = "SHOOT"
    DRIBBLE = "DRIBBLE"
    PRESS_BALL = "PRESS_BALL"
    MARK = "MARK"
    INTERCEPT = "INTERCEPT"
    TACKLE = "TACKLE"
    CLEAR = "CLEAR"
    IDLE = "IDLE"
    GK_DISTRIBUTE = "GK_DISTRIBUTE"


class AgentCommand(BaseModel):
    """One decision, deserialised from an Ollama structured output."""

    model_config = ConfigDict(extra="ignore", use_enum_values=False)

    type: CommandType = CommandType.IDLE
    target_player_id: str | None = None
    target: tuple[float, float] | None = None
    power: float = Field(default=0.7, ge=0.0, le=1.0)
    rationale: str = Field(default="", max_length=90)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        return COMMAND_JSON_SCHEMA

    @field_validator("rationale", mode="before")
    @classmethod
    def _shorten(cls, value: Any) -> str:
        text = value if isinstance(value, str) else str(value or "")
        return text.strip()[:90]

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if isinstance(data, AgentCommand):
            return data.model_dump()
        if isinstance(data, str):
            text = data.strip()
            if text.startswith("```"):
                text = text.strip("`")
                if text.lower().startswith("json"):
                    text = text[4:]
            try:
                data = json.loads(text)
            except (ValueError, TypeError):
                return {"type": CommandType.IDLE, "rationale": "parse error"}
        if isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict):
            return {"type": CommandType.IDLE, "rationale": "parse error"}
        out = dict(data)
        for alias in ("commandType", "command", "action", "cmd"):
            if alias in out and "type" not in out:
                out["type"] = out.pop(alias)
        raw_type = out.get("type")
        if isinstance(raw_type, str):
            normalised = raw_type.strip().upper().replace("-", "_").replace(" ", "_")
            out["type"] = _ALIASES.get(normalised, normalised)
        target = out.get("target")
        if isinstance(target, dict) and "x" in target and "y" in target:
            out["target"] = [target["x"], target["y"]]
        if isinstance(target, (list, tuple)) and len(target) >= 2:
            try:
                out["target"] = [float(target[0]), float(target[1])]
            except (ValueError, TypeError):
                out["target"] = None
        if out.get("target_player_id") is not None:
            out["target_player_id"] = str(out["target_player_id"])
        if "power" in out and out["power"] is not None:
            try:
                out["power"] = max(0.0, min(1.0, float(out["power"])))
            except (ValueError, TypeError):
                out["power"] = 0.7
        return out

    @classmethod
    def parse(cls, raw: Any) -> "AgentCommand":
        """Never raises: malformed model output becomes a safe IDLE."""
        try:
            return cls.model_validate(raw)
        except Exception:
            return cls(type=CommandType.IDLE, rationale="parse error")

    def to_json(self) -> str:
        return self.model_dump_json()


@dataclass
class Validation:
    command: AgentCommand
    reason: str | None = None

    @property
    def adjusted(self) -> bool:
        return self.reason is not None

    def as_event(self, player_id: str) -> dict[str, Any]:
        if not self.adjusted:
            return {}
        return {"type": "VALIDATION", "player": player_id,
                "text": f"{player_id}: {self.reason}",
                "command": self.command.type.value}


POSSESSION_ONLY = {
    CommandType.PASS, CommandType.SHOOT, CommandType.CLEAR,
    CommandType.DRIBBLE, CommandType.GK_DISTRIBUTE,
}


def _clamp_point(point: tuple[float, float] | None,
                 fallback: tuple[float, float]) -> tuple[float, float]:
    if point is None:
        point = fallback
    return (max(-HALF_LENGTH + 0.5, min(HALF_LENGTH - 0.5, float(point[0]))),
            max(-HALF_WIDTH + 0.5, min(HALF_WIDTH - 0.5, float(point[1]))))


def _best_teammate(state: GameState, player_id: str) -> str:
    me = state.players[player_id]
    mates = [p for p in state.team_players(me.team) if p.id != player_id]
    if not mates:
        return player_id
    direction = ATTACK_DIR[me.team]
    # Prefer an advanced, available teammate; stay deterministic.
    return min(mates, key=lambda p: (
        -direction * p.pos[0] + 0.15 * math.dist(me.pos, p.pos)
    )).id


def validate_command(command: AgentCommand, state: GameState,
                     player_id: str) -> Validation:
    """Semantic + environment validation before a command reaches physics.

    Rules handle certainty, the model handles uncertainty, validation makes
    sure the generated action is physically executable (the same three-layer
    pattern described in the AWS Agentic Football Cup write-up).
    """
    cmd = AgentCommand.parse(command.model_dump())
    me = state.players[player_id]
    team = me.team
    direction = ATTACK_DIR[team]
    ball = state.ball
    reason: str | None = None

    def repair(new_type: CommandType, why: str, **fields: Any) -> Validation:
        nonlocal reason
        reason = why
        cmd.type = new_type
        for key, value in fields.items():
            setattr(cmd, key, value)
        return Validation(cmd, reason)

    if cmd.type in POSSESSION_ONLY and not me.has_ball:
        # Cannot pass/shoot/clear air. Chase the ball instead.
        return repair(CommandType.PRESS_BALL,
                      f"{cmd.type.value} needs possession; player has no ball",
                      target_player_id=None,
                      target=(ball.pos[0], ball.pos[1]))

    if cmd.type is CommandType.GK_DISTRIBUTE and me.role != "GK":
        return repair(CommandType.PASS, "GK_DISTRIBUTE is only for goalkeepers",
                      target_player_id=_best_teammate(state, player_id))

    if me.has_ball and cmd.type in {
        CommandType.PRESS_BALL, CommandType.MARK, CommandType.INTERCEPT,
        CommandType.MOVE_TO, CommandType.IDLE, CommandType.TACKLE,
    }:
        # A model that says "chase" while carrying the ball would freeze play.
        goal_distance = abs(direction * HALF_LENGTH - me.pos[0])
        if goal_distance < 45.0:
            return repair(CommandType.SHOOT, "had the ball; took the shot",
                          target=(direction * HALF_LENGTH, 0.0),
                          target_player_id=None, power=0.85)
        return repair(CommandType.DRIBBLE, "had the ball; carried it forward",
                      target=(direction * HALF_LENGTH, me.pos[1] * 0.5),
                      target_player_id=None)

    if cmd.type is CommandType.GK_DISTRIBUTE:
        target_id = cmd.target_player_id
        valid = (target_id in state.players
                 and state.players[target_id].team == team
                 and target_id != player_id)
        if not valid:
            target_id = _best_teammate(state, player_id)
            reason = "invalid distribution target; picked a teammate"
        cmd.target_player_id = target_id
        return Validation(cmd, reason)

    if cmd.type is CommandType.PASS:
        target_id = cmd.target_player_id
        valid = target_id in state.players and state.players[target_id].team == team and target_id != player_id
        if not valid:
            target_id = _best_teammate(state, player_id)
            reason = "invalid pass target; picked nearest available teammate"
        cmd.target_player_id = target_id
        mate = state.players[target_id]
        lead = min(0.45, math.dist(me.pos, mate.pos) / 60.0)
        cmd.target = _clamp_point(cmd.target, (
            mate.pos[0] + mate.vel[0] * lead,
            mate.pos[1] + mate.vel[1] * lead,
        ))
        return Validation(cmd, reason)

    if cmd.type is CommandType.SHOOT:
        aim_y = cmd.target[1] if cmd.target else 0.0
        aim_y = max(-GOAL_HALF_WIDTH + 0.3, min(GOAL_HALF_WIDTH - 0.3, float(aim_y)))
        if cmd.target is None or abs(cmd.target[0]) < HALF_LENGTH - 5:
            reason = "shot target outside goal; aimed between the posts"
        cmd.target = (direction * HALF_LENGTH, aim_y)
        return Validation(cmd, reason)

    if cmd.type is CommandType.CLEAR:
        if direction * me.pos[0] < -10:
            return repair(CommandType.PASS, "clear is for the defensive third",
                          target_player_id=_best_teammate(state, player_id))
        cmd.target = _clamp_point(cmd.target, (direction * HALF_LENGTH, 0.0))
        return Validation(cmd, reason)

    if cmd.type is CommandType.TACKLE:
        opponents = state.team_players(state.other_team(team))
        near = [p for p in opponents if math.dist(me.pos, p.pos) < 8.0]
        # Tackle can be attempted when opponent is near the ball carrier
        # OR when ball is loose and opponent is near the ball position
        ball_carrier_near = any(
            p.id == ball.owner and math.dist(me.pos, p.pos) < 8.0
            for p in opponents
        )
        ball_loose_tackle = not ball.owner and any(
            math.dist(me.pos, p.pos) < 6.0 for p in near
        )
        if not (ball_carrier_near or ball_loose_tackle):
            # Keep as TACKLE with reason, instead of converting to PRESS_BALL
            cmd.target = (ball.pos[0], ball.pos[1])
            return Validation(cmd, "no opponent nearby - TACKLE command preserved")

    if cmd.type is CommandType.DRIBBLE:
        cmd.target = _clamp_point(cmd.target, (
            direction * HALF_LENGTH, me.pos[1] * 0.5
        ))
        return Validation(cmd, reason)

    if cmd.type in {CommandType.MOVE_TO, CommandType.SPRINT, CommandType.MARK,
                    CommandType.INTERCEPT, CommandType.PRESS_BALL}:
        fallback = (ball.pos[0], ball.pos[1])
        if cmd.type is CommandType.MARK and cmd.target is None:
            opponents = state.team_players(state.other_team(team))
            if opponents:
                threat = min(opponents, key=lambda p: direction * p.pos[0])
                fallback = (threat.pos[0] - direction * 1.5, threat.pos[1])
        if cmd.type is CommandType.INTERCEPT and cmd.target is None:
            lead = min(1.2, math.dist(ball.pos, me.pos) / 12.0)
            fallback = (ball.pos[0] + ball.vel[0] * lead,
                        ball.pos[1] + ball.vel[1] * lead)
        cmd.target = _clamp_point(cmd.target, fallback)
        return Validation(cmd, reason)

    # IDLE and anything unexpected.
    cmd.target = None
    cmd.target_player_id = None
    return Validation(cmd, reason)
