"""Pure Python team: high press, quick distribution, and a shot-taking GK.

Run:
    agentic-football play --home examples/best_team.py --away examples/best_team.py \
        --scripted --duration 30 --ui
"""
from typing import Any

from agentic_football import CallableModel, PlayerConfig, Team
from agentic_football import AgentCommand
from agentic_football.state import HALF_LENGTH, GOAL_HALF_WIDTH


# ---------------------------------------------------------------------------
# Helper utilities (pure Python)
# ---------------------------------------------------------------------------

def _distance(me: dict[str, Any], other: dict[str, Any]) -> float:
    """Euclidean distance between two position dicts."""
    return ((me["x"] - other["x"]) ** 2 + (me["y"] - other["y"]) ** 2) ** 0.5


def _ball_carrier(view: dict[str, Any]) -> dict[str, Any] | None:
    """The opponent currently carrying the ball, if any."""
    owner = view["ball"].get("owner")
    return next((o for o in view.get("opp", []) if o.get("id") == owner), None)


def _tackle_if_close(view: dict[str, Any], tackling_distance: float = 6.0) -> AgentCommand | None:
    """Tackle the actual ball carrier when within reach.

    Picking the *closest* opponent and hoping they have the ball misses the
    carrier whenever a team-mate of theirs is nearer.  We go straight for the
    player who owns the ball; a loose ball near an opponent can also be won.
    """
    me = view["you"]
    carrier = _ball_carrier(view)
    candidates: list[tuple[float, dict[str, Any]]] = []
    if carrier is not None:
        candidates.append((_distance(me, carrier), carrier))
    else:
        # Loose ball: challenge the nearest opponent to it.
        bx, by = view["ball"]["x"], view["ball"]["y"]
        for o in view.get("opp", []):
            d = math_dist(o["x"], o["y"], bx, by)
            if d < 8.0:
                candidates.append((_distance(me, o), o))
    if not candidates:
        return None
    dist, target = min(candidates, key=lambda item: item[0])
    if dist < tackling_distance:
        return AgentCommand(
            type="TACKLE",
            target=[target["x"], target["y"]],
            rationale="win the ball off the carrier",
        )
    return None


def math_dist(ax: float, ay: float, bx: float, by: float) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _run_to(view: dict[str, Any], target: tuple[float, float], rationale: str) -> AgentCommand:
    """Sprint when we have gas; otherwise jog at our stamina-scaled pace.

    Physics refuses to sprint below 0.5 stamina, so asking for SPRINT while
    tired would just waste the decision.  Fall back to an ordinary move.
    """
    tired = view["you"].get("sta", 1.0) <= 0.5
    return AgentCommand(
        type="MOVE_TO" if tired else "SPRINT",
        target=[target[0], target[1]],
        rationale=rationale if not tired else "pace yourself (low stamina)",
    )


def _predict_ball_position(view: dict[str, Any], time: float = 1.0) -> tuple[float, float]:
    ball = view["ball"]
    return (ball["x"] + ball.get("vx", 0.0) * time,
            ball["y"] + ball.get("vy", 0.0) * time)


def _shoot_if_in_range(view: dict[str, Any]) -> AgentCommand | None:
    """Shoot from range, aiming away from the keeper only when it blocks."""
    if not view["you"]["ball"]:
        return None
    me = view["you"]
    goal_dist = abs(me["x"] - 52.5 * me["attack_dir"])
    if goal_dist >= 40:
        return None
    gk = next((o for o in view.get("opp", []) if o.get("role") == "GK"), None)
    aim_y = 0.0
    if gk:
        goal_x = 52.5 * me["attack_dir"]
        gx, gy = gk.get("x", 0.0), gk.get("y", 0.0)
        gk_in_lane = (abs(goal_x - gx) < abs(goal_x - me["x"])
                      and abs(gy - me["y"]) < 5.0)
        if gk_in_lane:
            aim_y = -(GOAL_HALF_WIDTH - 0.6) if gy >= 0 else (GOAL_HALF_WIDTH - 0.6)
    return AgentCommand(
        type="SHOOT",
        target=[52.5 * me["attack_dir"], aim_y],
        power=0.9,
        rationale="in range, strike it",
    )


# ---------------------------------------------------------------------------
# Deterministic controllers
# ---------------------------------------------------------------------------

def keeper_fast(view: dict[str, Any]) -> AgentCommand:
    """Narrow the angle in the six-yard box and distribute quickly."""
    if view["you"]["ball"]:
        # Prefer a team-mate in space ahead; never hoof it to the striker by
        # accident (validation used to clear the target and default to the
        # most advanced player).
        mates = view.get("mates", [])
        direction = view["you"]["attack_dir"]
        ahead = [m for m in mates if direction * (m["x"] - view["you"]["x"]) > 5]
        mate = ahead[0] if ahead else (mates[0] if mates else None)
        return AgentCommand(
            type="GK_DISTRIBUTE",
            target_player_id=mate["id"] if mate else None,
            rationale="roll it out to a defender",
        )

    me, ball = view["you"], view["ball"]
    direction = me["attack_dir"]
    own_goal_x = -direction * HALF_LENGTH
    vx = ball.get("vx", 0.0) or 0.0
    vy = ball.get("vy", 0.0) or 0.0
    pred_x = ball["x"] + vx * 0.30
    pred_y = ball["y"] + vy * 0.30
    pred_depth = max(1.5, direction * (pred_x - own_goal_x))
    guard_x = own_goal_x + direction * 2.5
    guard_y = max(-8.0, min(8.0, pred_y * 2.5 / pred_depth))

    ball_depth = direction * (ball["x"] - own_goal_x)
    if 0.0 < ball_depth < 25.0:
        return _run_to(view, (ball["x"], ball["y"]), "guard the box and smother shots")
    return AgentCommand(type="MOVE_TO", target=[guard_x, guard_y],
                        rationale="narrow the shooting angle")


def defender_fast(view: dict[str, Any]) -> AgentCommand:
    """Win the ball back first; only mark when we are already in control."""
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
    tackle = _tackle_if_close(view, tackling_distance=6.0)
    if tackle:
        return tackle
    me, ball = view["you"], view["ball"]
    if ball.get("owner") is None:
        # Loose ball: run to it instead of tracking a distant opponent.
        return _run_to(view, (ball["x"], ball["y"]), "chase the loose ball")
    if ball.get("owner") in {m["id"] for m in view.get("mates", [])}:
        return AgentCommand(type="MARK", target=[ball["x"], ball["y"]],
                            rationale="cover the ball")
    # Opponent has it but we cannot reach: drop into a covering position.
    return AgentCommand(
        type="MOVE_TO",
        target=[ball["x"] - me["attack_dir"] * 4.0, ball["y"] * 0.6],
        rationale="hold the defensive shape",
    )


def midfielder_fast(view: dict[str, Any]) -> AgentCommand:
    """Shoot, tackle, press, or support the attack in space."""
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
    me, ball = view["you"], view["ball"]
    tackle = _tackle_if_close(view, tackling_distance=6.0)
    if tackle:
        return tackle
    if ball.get("owner") is None or ball.get("owner") in view.get("opp", []):
        return _run_to(view, (ball["x"], ball["y"]), "press the ball")
    # Team-mate has it: offer a forward passing lane rather than holding.
    return AgentCommand(
        type="MOVE_TO",
        target=[ball["x"] + me["attack_dir"] * 12, ball["y"] * 0.5],
        rationale="support the attack",
    )


def striker_fast(view: dict[str, Any]) -> AgentCommand:
    """Shoot, tackle, then press — never idle while the ball is loose."""
    shoot = _shoot_if_in_range(view)
    if shoot:
        return shoot
    me, ball = view["you"], view["ball"]
    if me["ball"]:
        return AgentCommand(
            type="DRIBBLE",
            target=[me["x"] + me["attack_dir"] * 12, me["y"]],
            rationale="drive at the back line",
        )
    tackle = _tackle_if_close(view, tackling_distance=6.0)
    if tackle:
        return tackle
    return _run_to(view, (ball["x"], ball["y"]), "press the ball with pace")


# ---------------------------------------------------------------------------
# Team assembly
# ---------------------------------------------------------------------------

team = Team(
    name="Best Python XI",
    color="#ff5722",
    short="BPX",
    side="home",
    tactics="high press; tackle the carrier; quick distribution; shoot from range",
    players=[
        PlayerConfig(role="GK", model=CallableModel(keeper_fast)),
        PlayerConfig(role="DEF", model=CallableModel(defender_fast)),
        PlayerConfig(role="MID", model=CallableModel(midfielder_fast)),
        PlayerConfig(role="MID", model=CallableModel(striker_fast)),
        PlayerConfig(role="STR", model=CallableModel(striker_fast)),
    ],
)
