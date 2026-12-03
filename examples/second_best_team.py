"""Pure Python team: every player can shoot when possible, and the goalkeeper
predicts the ball's future position to intercept it.

Run:
    agentic-football play --home examples/best_team.py --away examples/best_team.py \
        --scripted --duration 30 --ui
"""

from typing import Any

from agentic_football import CallableModel, PlayerConfig, Team
from agentic_football import AgentCommand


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
    # Check if the closest opponent has the ball
    opponent_has_ball = (closest.get("ball", False)
                         or view["ball"].get("owner") == closest.get("id"))
    if _distance(me, closest) < tackling_distance and opponent_has_ball:
        return AgentCommand(
            type="TACKLE",
            target=[closest["x"], closest["y"]],
            rationale="pounce on the ball carrier",
        )
    return None


def _shoot_if_in_range(view: dict[str, Any]) -> AgentCommand | None:
    """Return a SHOOT command if the player has the ball and is within shooting range,
    else None. Aims for corners if opponent GK is in the way."""
    if not view["you"]["ball"]:
        return None
    me = view["you"]
    goal_dist = abs(me["x"] - 52.5 * me["attack_dir"])
    if goal_dist < 40:               # shooting zone (extended range)
        # Check if opponent GK is in the shooting lane
        opponent_gk = None
        for opponent in view.get("opp", []):
            if opponent.get("role") == "GK":
                opponent_gk = opponent
                break
        if opponent_gk:
            # GK is in the way - aim for the corner opposite to GK position
            gk_y = opponent_gk.get("y", 0)
            # Aim for the far post corner (well inside to go inside the cage)
            aim_y = -3.0 if gk_y >= 0 else 3.0
        else:
            # No GK in way - aim for center
            aim_y = 0.0
        return AgentCommand(
            type="SHOOT",
            target=[52.5 * me["attack_dir"], aim_y],
            power=0.9,
            rationale="in range, strike it",
        )
    return None


def _predict_ball_position(view: dict[str, Any], time: float = 1.0) -> tuple[float, float]:
    """Extrapolate ball position assuming constant velocity.

    The view's ball dict contains 'x', 'y', 'vx', 'vy' (from BallState.brief).
    """
    ball = view["ball"]
    future_x = ball["x"] + ball.get("vx", 0.0) * time
    future_y = ball["y"] + ball.get("vy", 0.0) * time
    return future_x, future_y


# ---------------------------------------------------------------------------
# Deterministic fast‑rule functions (Python only)
# ---------------------------------------------------------------------------

def keeper_fast(view: dict[str, Any]) -> AgentCommand:
    """Pure‑Python goalkeeper: predict ball position and move to intercept it.

    If the keeper already has the ball, distribute to a mate.
    Otherwise we predict where the ball will be after ``time`` seconds and
    move to that spot.
    """
    if view["you"]["ball"]:
        mate = view["mates"][0] if view["mates"] else None
        return AgentCommand(
            type="GK_DISTRIBUTE",
            target_player_id=mate["id"] if mate else None,
            rationale="roll it out to a defender",
        )
    # Sprint with the ball between decision ticks so shots can be smothered.
    ball = view["ball"]
    direction = view["you"]["attack_dir"]
    ball_depth = direction * (ball["x"] + direction * 52.5)
    if 0.0 < ball_depth < 52.5:
        return AgentCommand(
            type="SPRINT",
            target=[ball["x"], ball["y"]],
            rationale="sprint to track the ball",
        )
    future_x, future_y = _predict_ball_position(view, time=1.5)
    return AgentCommand(
        type="MOVE_TO",
        target=[future_x, future_y],
        rationale="intercept predicted ball position",
    )


def defender_fast(view: dict[str, Any]) -> AgentCommand:
    """Pure‑Python defender: tackle when an opponent is close, otherwise mark.

    Additionally, if the defender has the ball and is in range, shoot.
    """
    # Shoot if we have the ball and are in range
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
    # Try tackle if an opponent is nearby
    tackle = _tackle_if_close(view, tackling_distance=5.0)
    if tackle:
        return tackle
    # No tackle opportunity – mark the closest opponent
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
    """Pure‑Python midfielder: shoot if possible, tackle if opponent close,
    otherwise move to hold the centre."""
    # Shoot if we have the ball and are in range
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
    # Tackle attempt when we don't have the ball and an opponent is near
    if not view["you"]["ball"]:
        tackle = _tackle_if_close(view, tackling_distance=5.0)
        if tackle:
            return tackle
    # Default movement – hold the centre
    ball = view["ball"]
    me = view["you"]
    return AgentCommand(
        type="MOVE_TO",
        target=[ball["x"] - me["attack_dir"] * 6, ball["y"] * 0.6],
        rationale="hold the centre",
    )


def striker_fast(view: dict[str, Any]) -> AgentCommand:
    """Pure‑Python striker: shoot when in range, dribble otherwise; press when out of possession.

    Also attempts a tackle only if an opponent gets very close to our goal (not
    implemented here – could add similar to defender).
    """
    # Shoot if we have the ball and are in range
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
     # If we have the ball but not in range, dribble forward
    if view["you"]["ball"]:
        return AgentCommand(
            type="DRIBBLE",
            target=[view["you"]["x"] + view["you"]["attack_dir"] * 12, view["you"]["y"]],
            rationale="drive at the back line",
        )
    else:
        tackle = _tackle_if_close(view, tackling_distance=5.0)
        if tackle:
            return tackle
    # Out of possession – press the ball
    ball = view["ball"]
    return AgentCommand(
        type="SPRINT",
        target=[ball["x"], ball["y"]],
        rationale="sprint to lead the press",
    )


# ---------------------------------------------------------------------------
# Team assembly (pure Python – no OllamaModel)
# ---------------------------------------------------------------------------

team = Team(
    name="Best Second Python XI",
    color="#2d22ff",       # vivid orange to stand out
    short="BPX",
    side="home",
    tactics="pure Python controllers; every outfield player can shoot when possible; goalkeeper predicts ball position",
    players=[
        # Goalkeeper – predicts ball position to intercept
        PlayerConfig(role="GK", model=CallableModel(keeper_fast)),

        # Centre‑back – tackle/mark, shoot if they get the ball
        PlayerConfig(role="DEF", model=CallableModel(defender_fast)),

        # Defensive mid – hold centre, occasional shoot/tackle
        PlayerConfig(
            role="MID",
            model=CallableModel(midfielder_fast),
        ),

        # Attacking mid – can shoot/tackle via same function
        PlayerConfig(
            role="MID",
            model=CallableModel(striker_fast),  # reuse striker logic for variety
        ),

        # Striker – shoot when possible, dribble otherwise
        PlayerConfig(
            role="STR",
            model=CallableModel(striker_fast),
        ),
    ],
)
