"""Tune the dynamic prompt from agent code — the AWS-style adaptation loop.

Every tick the engine rebuilds the prompt from the live state: who is deciding,
every player's position, the ball, score, game time, team id and team stats.
You can tune the built-in context with ``PromptContext`` or replace the whole
builder with ``prompt_fn`` (or subclass Agent and override ``build_prompt``).
"""

from typing import Any

from agentic_football import (
    OllamaModel, PlayerConfig, PromptContext, Team, contextual_prompt,
)

model = OllamaModel("lfm3:latest", temperature=0.1, num_predict=64, timeout=5.0)

# Built-in context, tuned per role: strikers shoot from further out, defenders
# only need nearby positions and the score (shorter prompt = lower latency).
striker_context = PromptContext(shoot_range=38.0, include_stats=True,
                                include_positions=True, max_nearby=2)
defender_context = PromptContext(shoot_range=25.0, include_stats=False,
                                 include_coach=True, max_nearby=1)


def striker_prompt(view: dict[str, Any]) -> str:
    """A fully custom builder: start from facts, add role-specific intent."""
    me = view["you"]
    ball = view["ball"]
    score = view["score"]
    stats = view.get("stats", {})
    context = contextual_prompt(view, "STR", striker_context)
    if me["ball"]:
        return context + (
            f" You are {me['id']} at ({me['x']},{me['y']}); "
            f"goal is {abs(52.5 * me['attack_dir'] - me['x']):.0f}m away. "
            "We have " + str(stats.get("shots", 0)) + " shots — "
            "SHOOT first time unless a teammate is completely free."
        )
    if ball["owner"] is None:
        return context + f" Sprint to the ball at ({ball['x']},{ball['y']})."
    return context + (f" Score is {score['us']}-{score['them']}; "
                      "find space between the lines.")


class MidfielderAgentPrompt:
    """Callable object alternative to a function."""

    def __call__(self, view: dict[str, Any]) -> str:
        context = contextual_prompt(view, "MID", PromptContext(shoot_range=30.0))
        return context + " Recycle possession; never pass backwards under pressure."


team = Team(
    name="Dynamic Dynamo",
    color="#ffd166",
    short="DD",
    side="home",
    formation="1-1-2",
    tactics="adapt to the score and the ball; shoot early",
    model=model,
    players=[
        PlayerConfig(role="GK", prompt_context=PromptContext(include_stats=False)),
        PlayerConfig(role="DEF", prompt_context=defender_context),
        PlayerConfig(role="MID", system_prompt=MidfielderAgentPrompt()),
        PlayerConfig(role="STR", system_prompt=striker_prompt, fast_rules=False),
        PlayerConfig(role="STR", prompt_context=striker_context, fast_rules=False),
    ],
)
