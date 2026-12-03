"""Pure Python team: every player can shoot when possible, and the goalkeeper
narrows the shooting angle and smothers shots in the six-yard box.

Run:
    agentic-football play --home examples/best_team.py --away examples/best_team.py \
        --scripted --duration 30 --ui
"""
from typing import Any

from agentic_football import CallableModel, PlayerConfig, Team
from agentic_football import AgentCommand
from agentic_football.state import HALF_LENGTH


# ---------------------------------------------------------------------------
# Helper utilities (pure Python)
# ---------------------------------------------------------------------------

def _distance(me: dict[str, Any], other: dict[str, Any]) -> float:
    """Euclidean distance between two position dicts."""
    return ((me["x"] - other["x"]) ** 2 + (me["y"] - other["y"]) ** 2) ** 0.5


def _tackle_if_close(view: dict[str, Any], tackling_distance: float = 5.0) -> AgentCommand | None:
    """Return a TACKLE command if the closest opponent is within reach AND has the ball, else None."""
    if not view["opp"]:
        return None
    me = view["you"]
    closest = min(view["opp"], key=lambda o: _distance(me, o))
    # A player brief has `ball` (bool) and `id` — there is no `owner` key.
    opponent_has_ball = (
        closest.get("ball", False)
        or view["ball"].get("owner") == closest.get("id")
    )
    if _distance(me, closest) < tackling_distance and opponent_has_ball:
        return AgentCommand(
            type="TACKLE",
            target=[closest["x"], closest["y"]],
            rationale="pounce on the ball carrier",
        )
    return None


def _predict_ball_position(view: dict[str, Any], time: float = 1.0) -> tuple[float, float]:
    """Extrapolate ball position assuming constant velocity."""
    ball = view["ball"]
    future_x = ball["x"] + ball.get("vx", 0.0) * time
    future_y = ball["y"] + ball.get("vy", 0.0) * time
    return future_x, future_y


def _shoot_if_in_range(view: dict[str, Any]) -> AgentCommand | None:
    """Shoot when in range; only aim around the GK when it is in the shot lane."""
    if not view["you"]["ball"]:
        return None
    me = view["you"]
    goal_dist = abs(me["x"] - 52.5 * me["attack_dir"])
    if goal_dist >= 40:               # shooting zone (extended range)
        return None
    opponent_gk = next(
        (o for o in view.get("opp", []) if o.get("role") == "GK"), None
    )
    aim_y = 0.0
    if opponent_gk:
        ball_x, goal_x = me["x"], 52.5 * me["attack_dir"]
        gk_x = opponent_gk.get("x", 0.0)
        gk_y = opponent_gk.get("y", 0.0)
        # Only the keeper closer to the goal than the shooter and roughly on
        # the shot line actually blocks the view of goal.
        gk_in_lane = (
            abs(goal_x - gk_x) < abs(goal_x - ball_x)
            and abs(gk_y - me["y"]) < 5.0
        )
        if gk_in_lane:
            aim_y = -3.0 if gk_y >= 0 else 3.0
    return AgentCommand(
        type="SHOOT",
        target=[52.5 * me["attack_dir"], aim_y],
        power=0.9,
        rationale="in range, strike it",
    )


# ---------------------------------------------------------------------------
# Deterministic fast‑rule functions (Python only)
# ---------------------------------------------------------------------------

def keeper_fast(view: dict[str, Any]) -> AgentCommand:
    """Narrow the shooting angle from inside the six-yard box.

    A keeper only gets the 1.6 m catch radius while inside the goal box, so we
    stay 3 m off the goal line and stand on the line between the ball and the
    middle of the goal.  Two-second velocity extrapolation (used previously)
    sent the keeper wide of the goal and out of the box, so shots went in.
    """
    if view["you"]["ball"]:
        mate = view["mates"][0] if view["mates"] else None
        return AgentCommand(
            type="GK_DISTRIBUTE",
            target_player_id=mate["id"] if mate else None,
            rationale="roll it out to a defender",
        )

    me = view["you"]
    ball = view["ball"]
    direction = me["attack_dir"]
    own_goal_x = -direction * HALF_LENGTH

    # Short look-ahead (shots are fast; long extrapolation overshoots badly).
    vx = ball.get("vx", 0.0) or 0.0
    vy = ball.get("vy", 0.0) or 0.0
    pred_x = ball["x"] + vx * 0.30
    pred_y = ball["y"] + vy * 0.30
    pred_depth = max(1.5, direction * (pred_x - own_goal_x))

    # Stand on the ball -> goal-centre line, three metres off our goal line.
    guard_depth = 3.0
    guard_x = own_goal_x + direction * guard_depth
    guard_y = max(-8.0, min(8.0, pred_y * guard_depth / pred_depth))

    # A SPRINT target is recomputed by physics relative to its own position,
    # so the keeper can run with the ball between 6-second decision ticks.
    # Sprint only when the ball is in our half, to conserve stamina.
    ball_depth = direction * (ball["x"] - own_goal_x)
    if 0.0 < ball_depth < 52.5:  # anywhere in our half
        return AgentCommand(
            type="SPRINT",
            target=[ball["x"], ball["y"]],
            rationale="sprint to track the ball and smother the shot",
        )

    # Ball elsewhere: hold the angle-narrowing guard position in the box.
    return AgentCommand(
        type="MOVE_TO",
        target=[guard_x, guard_y],
        rationale="narrow the shooting angle",
    )


def defender_fast(view: dict[str, Any]) -> AgentCommand:
    """Pure‑Python defender: tackle when an opponent is close, otherwise mark."""
    tackle = _tackle_if_close(view, tackling_distance=5.0)
    if tackle:
        return tackle
    me = view["you"]
    if view["opp"]:
        closest = min(view["opp"], key=lambda o: _distance(me, o))
        return AgentCommand(
            type="MARK",
            target=[closest["x"], closest["y"]],
            rationale="mark the threat",
        )
    return AgentCommand(type="IDLE", rationale="no opponents nearby")


def midfielder_fast(view: dict[str, Any]) -> AgentCommand:
    """Midfielder: shoot, tackle, or hold the centre."""
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
    if not view["you"]["ball"]:
        tackle = _tackle_if_close(view, tackling_distance=5.0)
        if tackle:
            return tackle
    ball = view["ball"]
    me = view["you"]
    return AgentCommand(
        type="MOVE_TO",
        target=[ball["x"] - me["attack_dir"] * 6, ball["y"] * 0.6],
        rationale="hold the centre",
    )


def striker_fast(view: dict[str, Any]) -> AgentCommand:
    """Striker: shoot when possible, dribble otherwise; press out of possession."""
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
    if view["you"]["ball"]:
        return AgentCommand(
            type="DRIBBLE",
            target=[view["you"]["x"] + view["you"]["attack_dir"] * 12, view["you"]["y"]],
            rationale="dribble forward",
        )
    ball = view["ball"]
    return AgentCommand(
        type="PRESS_BALL",
        target=[ball["x"], ball["y"]],
        rationale="lead the press",
    )


# ---------------------------------------------------------------------------
# Team assembly (pure Python – no OllamaModel)
# ---------------------------------------------------------------------------

team = Team(
    name="Best Python XI",
    color="#ff5722",       # vivid orange to stand out
    short="BPX",
    side="home",
    tactics="pure Python controllers; all outfield players shoot in range; keeper narrows the angle and saves",
    players=[
        PlayerConfig(role="GK", model=CallableModel(keeper_fast)),
        PlayerConfig(role="DEF", model=CallableModel(defender_fast)),
        PlayerConfig(role="MID", model=CallableModel(midfielder_fast)),
        PlayerConfig(role="MID", model=CallableModel(striker_fast)),
        PlayerConfig(role="STR", model=CallableModel(striker_fast)),
    ],
)
