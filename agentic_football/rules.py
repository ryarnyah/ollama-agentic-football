"""Deterministic fast decisions and confidence-based routing.

The AWS hybrid pipeline follows "rules handle certainty, LLMs handle
uncertainty". Here `propose()` attaches a confidence to every rule-based
suggestion; the engine routes it to the fast path only when it clears the
player's `fast_threshold`, otherwise the LLM decides. Roles can also be chosen
per tick by the model (see `suggest_role` for the deterministic fallback).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .commands import AgentCommand, CommandType
from .state import HALF_LENGTH, HALF_WIDTH


@dataclass
class DecisionProposal:
    command: AgentCommand
    confidence: float
    reason: str


def _proposal(command: AgentCommand, confidence: float,
              reason: str) -> DecisionProposal:
    return DecisionProposal(command=command, confidence=confidence,
                            reason=reason)


def suggest_role(view: dict[str, Any]) -> str:
    """Fill the team's weakest role slot (emergent, no orchestrator)."""
    me = view["you"]
    if me.get("role") == "GK":
        return "GK"
    mates = view.get("mates", [])
    counts = Counter(m.get("role_now", m.get("role", "MID")) for m in mates)
    ball = view["ball"]
    direction = me["attack_dir"]
    # Near our own goal we need cover; near their goal we need a runner.
    priority = ("DEF", "MID", "STR") if direction * ball["x"] < 0 else ("STR", "MID", "DEF")
    return min(priority, key=lambda role: (counts[role], priority.index(role)))


def propose(view: dict[str, Any]) -> DecisionProposal:
    """High-confidence rule decisions; lower-confidence ones go to the LLM."""
    me = view["you"]
    ball = view["ball"]
    mates = view.get("mates", [])
    opponents = view.get("opp", [])
    role = me.get("role_now", me["role"])
    pos = (me["x"], me["y"])
    ball_pos = (ball["x"], ball["y"])
    direction = me["attack_dir"]
    distance = math.dist(pos, ball_pos)

    def mate_ahead() -> dict[str, Any] | None:
        candidates = [m for m in mates if direction * (m["x"] - me["x"]) > 4.0]
        return min(candidates, key=lambda m: -direction * m["x"]) if candidates else None

    if role == "GK":
        if me["ball"]:
            target = mate_ahead() or (mates[0] if mates else None)
            cmd = AgentCommand(
                type=CommandType.GK_DISTRIBUTE,
                target_player_id=target["id"] if target else None,
                rationale="distribute to defence",
            )
            return _proposal(cmd, 0.95, "keeper in possession")
        if ball["owner"] is None and distance < 5.0:
            cmd = AgentCommand(type=CommandType.PRESS_BALL,
                               target=list(ball_pos), rationale="claim loose ball")
            return _proposal(cmd, 0.9, "keeper claims loose ball")
        cmd = AgentCommand(
            type=CommandType.MOVE_TO,
            target=[-direction * (HALF_LENGTH - 4.0),
                    max(-7.0, min(7.0, ball_pos[1] * 0.4))],
            rationale="hold the goal line",
        )
        return _proposal(cmd, 0.98, "keeper holds line")

    nearest_opponent = min(
        (math.dist(pos, (o["x"], o["y"])) for o in opponents), default=99.0
    )
    goal_distance = abs(direction * HALF_LENGTH - pos[0])

    if not me["ball"]:
        if ball["owner"] is None or ball["owner"] in {m["id"] for m in mates}:
            if distance < 6.0:
                cmd = AgentCommand(type=CommandType.TACKLE,
                                   target=list(ball_pos), rationale="win the ball back")
                return _proposal(cmd, 0.86, "opponent within tackling range")
            if distance > 18.0:
                cmd = AgentCommand(
                    type=CommandType.MOVE_TO,
                    target=[max(-HALF_WIDTH, min(HALF_WIDTH,
                                                 ball_pos[0] - direction * 8)),
                             max(-25.0, min(25.0, ball_pos[1] * 0.6))],
                    rationale="hold shape and cover space",
                )
                return _proposal(cmd, 0.8, "team in possession, hold shape")
            cmd = AgentCommand(type=CommandType.PRESS_BALL,
                               target=list(ball_pos), rationale="close the ball down")
            return _proposal(cmd, 0.92, "loose ball, press")
        if distance < 6.0:
            cmd = AgentCommand(type=CommandType.TACKLE,
                               target=list(ball_pos), rationale="win the ball back")
            return _proposal(cmd, 0.86, "opponent within tackling range")
        cmd = AgentCommand(type=CommandType.MARK,
                           target=[ball_pos[0] - direction * 1.5, ball_pos[1]],
                           rationale="mark the passing lane")
        return _proposal(cmd, 0.7, "mark the holder")

    # In possession.
    if nearest_opponent < 2.0:
        target = mate_ahead()
        if target:
            cmd = AgentCommand(type=CommandType.PASS,
                               target_player_id=target["id"], power=0.7,
                               rationale="pressured, lay it off")
            return _proposal(cmd, 0.66, "under pressure, pass")
    in_box = direction * pos[0] > HALF_LENGTH - 20.0
    if in_box or (goal_distance < 35.0 and nearest_opponent > 1.2):
        aim_y = max(-2.8, min(2.8, pos[1] * 0.18))
        cmd = AgentCommand(type=CommandType.SHOOT,
                           target=[direction * HALF_LENGTH, aim_y], power=0.9,
                           rationale="shoot while the lane is open")
        return _proposal(cmd, 0.88, "shooting lane open")
    target = mate_ahead()
    if target and nearest_opponent < 6.0:
        cmd = AgentCommand(type=CommandType.PASS,
                           target_player_id=target["id"], power=0.6,
                           rationale="find the forward pass")
        return _proposal(cmd, 0.64, "forward pass available")
    cmd = AgentCommand(
        type=CommandType.DRIBBLE,
        target=[direction * HALF_LENGTH, max(-20.0, min(20.0, pos[1]))],
        power=0.7, rationale="carry the ball forward",
    )
    return _proposal(cmd, 0.45, "carry the ball")


def fast_decide(view: dict[str, Any]) -> AgentCommand | None:
    """Backwards-compatible helper: the highest-confidence rule command."""
    return propose(view).command
