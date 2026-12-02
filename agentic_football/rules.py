"""Deterministic fast decisions for unambiguous situations.

Rules handle certainty, the model handles uncertainty. A player configured with
`fast_rules=True` skips inference when this function has a high-confidence
answer, which keeps the 1-second budget for genuinely tactical moments.
"""

from __future__ import annotations

import math
from typing import Any

from .commands import AgentCommand, CommandType
from .state import HALF_LENGTH, HALF_WIDTH


def fast_decide(view: dict[str, Any]) -> AgentCommand | None:
    me = view["you"]
    ball = view["ball"]
    mates = view.get("mates", [])
    opponents = view.get("opp", [])
    role = me["role"]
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
            return AgentCommand(
                type=CommandType.GK_DISTRIBUTE,
                target_player_id=target["id"] if target else None,
                rationale="distribute to defence",
            )
        if ball["owner"] is None and distance < 5.0:
            return AgentCommand(type=CommandType.PRESS_BALL,
                                target=list(ball_pos), rationale="claim loose ball")
        return AgentCommand(
            type=CommandType.MOVE_TO,
            target=[-direction * (HALF_LENGTH - 4.0), max(-7.0, min(7.0, ball_pos[1] * 0.4))],
            rationale="hold the goal line",
        )

    nearest_opponent = min(
        (math.dist(pos, (o["x"], o["y"])) for o in opponents), default=99.0
    )
    goal_distance = abs(direction * HALF_LENGTH - pos[0])

    if not me["ball"]:
        if ball["owner"] is None or ball["owner"] in {m["id"] for m in mates}:
            if distance > 18.0:
                return AgentCommand(
                    type=CommandType.MOVE_TO,
                    target=[max(-HALF_WIDTH, min(HALF_WIDTH, ball_pos[0] - direction * 8)),
                            max(-25.0, min(25.0, ball_pos[1] * 0.6))],
                    rationale="hold shape and cover space",
                )
            return AgentCommand(type=CommandType.PRESS_BALL,
                                target=list(ball_pos), rationale="close the ball down")
        if distance < 2.5:
            return AgentCommand(type=CommandType.TACKLE,
                                target=list(ball_pos), rationale="win the ball back")
        return AgentCommand(
            type=CommandType.MARK,
            target=[ball_pos[0] - direction * 1.5, ball_pos[1]],
            rationale="mark the passing lane",
        )

    # In possession.
    if nearest_opponent < 2.0:
        target = mate_ahead()
        if target:
            return AgentCommand(type=CommandType.PASS,
                                target_player_id=target["id"], power=0.7,
                                rationale="pressured, lay it off")
    if goal_distance < 8.0 or (goal_distance < 26.0 and nearest_opponent > 1.5):
        aim_y = max(-2.8, min(2.8, pos[1] * 0.18))
        return AgentCommand(type=CommandType.SHOOT,
                            target=[direction * HALF_LENGTH, aim_y], power=0.9,
                            rationale="shoot while the lane is open")
    target = mate_ahead()
    if target and nearest_opponent < 6.0:
        return AgentCommand(type=CommandType.PASS,
                            target_player_id=target["id"], power=0.6,
                            rationale="find the forward pass")
    return AgentCommand(
        type=CommandType.DRIBBLE,
        target=[direction * HALF_LENGTH, max(-20.0, min(20.0, pos[1]))],
        power=0.7, rationale="carry the ball forward",
    )
