"""Program players entirely in Python — no LLM inference required.

    agentic-football play --home examples/python_team.py --away examples/python_team.py \
        --scripted --duration 30 --ui
"""

from typing import Any

from agentic_football import AgentCommand, CallableModel, PlayerConfig, Team


def striker(view: dict[str, Any]) -> AgentCommand:
    me, ball = view["you"], view["ball"]
    if me["ball"]:
        goal_distance = abs(me["x"] - 52.5 * me["attack_dir"])
        if goal_distance < 28:
            return AgentCommand(type="SHOOT", target=[52.5 * me["attack_dir"], 0.0],
                                power=0.9, rationale="in range, strike it")
        return AgentCommand(type="DRIBBLE",
                            target=[me["x"] + me["attack_dir"] * 12, me["y"]],
                            rationale="drive at the back line")
    return AgentCommand(type="SPRINT", target=[ball["x"], ball["y"]],
                        rationale="sprint to lead the press")


def midfielder(view: dict[str, Any]) -> AgentCommand:
    ball = view["ball"]
    mates = view["mates"]
    if view["you"]["ball"]:
        target = mates[0] if mates else None
        if target:
            return AgentCommand(type="PASS", target_player_id=target["id"],
                                rationale="switch the play")
    return AgentCommand(type="MOVE_TO",
                        target=[ball["x"] - view["you"]["attack_dir"] * 6,
                                ball["y"] * 0.6],
                        rationale="hold the centre")


def defender(view: dict[str, Any]) -> AgentCommand:
    ball = view["ball"]
    if view["you"]["ball"]:
        return AgentCommand(type="CLEAR", power=0.8, rationale="get it away")
    return AgentCommand(type="MARK", target=[ball["x"], ball["y"]],
                        rationale="shield the goal")


def keeper(view: dict[str, Any]) -> AgentCommand:
    if view["you"]["ball"]:
        mate = view["mates"][0] if view["mates"] else None
        return AgentCommand(type="GK_DISTRIBUTE",
                            target_player_id=mate["id"] if mate else None,
                            rationale="roll it out")
    # Sprint along the goal line with the ball so a shot can be smothered.
    return AgentCommand(type="SPRINT",
                        target=[-view["you"]["attack_dir"] * 50,
                                view["ball"]["y"] * 0.8],
                        rationale="shuffle with the ball")


team = Team(
    name="Python XI",
    color="#ffd166",
    short="PX",
    side="home",
    tactics="scripted controllers, fully deterministic",
    players=[
        PlayerConfig(role="GK", model=CallableModel(keeper), fast_rules=False),
        PlayerConfig(role="DEF", model=CallableModel(defender)),
        PlayerConfig(role="DEF", model=CallableModel(defender)),
        PlayerConfig(role="MID", model=CallableModel(midfielder)),
        PlayerConfig(role="STR", model=CallableModel(striker)),
    ],
)
