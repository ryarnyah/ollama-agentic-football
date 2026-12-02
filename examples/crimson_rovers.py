"""A prompt-tuned squad. Every player picks its own Ollama model via the API."""

from agentic_football import OllamaModel, PlayerConfig, Team

# Local model that fits the 1-second decision budget. Swap the name for any
# model you have pulled (`ollama list`) — e.g. OllamaModel("qwen2.5:3b").
fast = OllamaModel("lfm3:latest", options={"temperature": 0, "num_predict": 64},
                   timeout=1.0)

team = Team(
    name="Crimson Rovers",
    color="#ef476f",
    short="CR",
    side="home",
    formation="4-3-2",
    tactics="press high, keep the ball on the ground, shoot early",
    model=fast,  # default model for the squad
    players=[
        PlayerConfig(
            role="GK", number=0, name="The Wall",
            model=OllamaModel("lfm3:latest", timeout=0.9),
            # system_prompt can be a function; a lambda keeps static prompts terse.
            system_prompt=lambda view: (
                "Stay on your line. Catch anything within reach and always "
                "distribute to a defender, never to a striker."
            ),
            fast_rules=True,
        ),
        PlayerConfig(role="DEF", number=1, name="Iron", fast_rules=True, model=OllamaModel("driaforall/tiny-agent-a:0.5b"),
                     system_prompt="Mark the closest forward. Step up to intercept "
                                   "when the opponent receives with their back to goal."),
        PlayerConfig(role="DEF", number=2, name="Stone", fast_rules=True, model=OllamaModel("driaforall/tiny-agent-a:0.5b"),
                     system_prompt="Cover the far post. Clear any ball into the box. "
                                   "Never dribble in your own penalty area."),
        PlayerConfig(role="MID", number=3, name="Engine", fast_rules=True, model=OllamaModel("driaforall/tiny-agent-a:0.5b"),
                     system_prompt="You are the metronome. Offer short passing lanes, "
                                   "recycle possession and press immediately after losing it."),
        PlayerConfig(
            role="STR", number=4, name="Blade",
            # A different model can be chosen per role — just like BedrockModel.
            model=OllamaModel("driaforall/tiny-agent-a:0.5b", options={"temperature": 0,
                                                       "num_predict": 72},
                              timeout=1.0),
            system_prompt="Run between the last defender and the goalkeeper. "
                          "Shoot first time when you have a lane; otherwise lay it off.",
        ),
    ],
)
