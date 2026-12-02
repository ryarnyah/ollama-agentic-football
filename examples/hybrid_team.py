"""Hybrid decision pipeline: deterministic fast path + LLM for ambiguity.

Tools are plain Python functions over the compact state view. Their output is
injected into the LLM prompt, so the model spends tokens on tactics rather than
on re-deriving distances (this is the AWS 'Gateway as state tools' pattern).
"""

from typing import Any

from agentic_football import AgentMemory, OllamaModel, PlayerConfig, Team


def pressure_map(view: dict[str, Any]) -> dict[str, float]:
    me = view["you"]
    return {
        opponent["id"]: round(((me["x"] - opponent["x"]) ** 2 +
                               (me["y"] - opponent["y"]) ** 2) ** 0.5, 1)
        for opponent in view["opp"]
    }


model = OllamaModel("lfm3:latest", options={"temperature": 0, "num_predict": 64},
                    timeout=1.0)

team = Team(
    name="Hybrid United",
    color="#06d6a0",
    short="HU",
    side="home",
    tactics="fast rules for obvious situations, LLM reasoning for the rest",
    model=model,
    players=[
        PlayerConfig(role="GK", fast_rules=True, memory=AgentMemory(max_items=4)),
        PlayerConfig(role="DEF", fast_rules=True, tools=[pressure_map]),
        PlayerConfig(role="DEF", tools=[pressure_map]),
        PlayerConfig(role="MID", tools=[pressure_map],
                     memory=AgentMemory(max_items=6)),
        PlayerConfig(role="STR", fast_rules=True,
                     system_prompt="Decide when the fast rule does not apply: "
                                   "press or drop, pass or carry."),
    ],
)
