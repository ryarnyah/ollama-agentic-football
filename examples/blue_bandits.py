"""A counter-attacking squad with its own prompts and model choices."""

from agentic_football import OllamaModel, PlayerConfig, Team

keeper = OllamaModel("lfm3:latest", timeout=0.9)
outfield = OllamaModel("lfm3:latest", options={"temperature": 0, "num_predict": 64},
                       timeout=1.0)

team = Team(
    name="Blue Bandits",
    color="#4cc9f0",
    short="BB",
    side="away",
    formation="4-2-3",
    tactics="absorb pressure, stay compact, break fast into the channels",
    model=outfield,
    players=[
        PlayerConfig(role="GK", name="Guardian", model=keeper, fast_rules=True,
                     system_prompt="Command your box, sprint off your line for loose balls, "
                                   "then start the counter with a flat pass."),
        PlayerConfig(role="DEF", name="Fence", fast_rules=True,
                     system_prompt="Keep two defenders between the striker and goal. "
                                   "Sprint back and tackle only when the ball carrier steps into you."),
        PlayerConfig(role="DEF", name="Anchor", fast_rules=True,
                     system_prompt="Drop into the back line when possession is lost. "
                                   "Clear long and high under pressure."),
        PlayerConfig(role="MID", name="Spark", fast_rules=True,
                     system_prompt="Win the ball, then look immediately for the runner. "
                                   "Avoid backward passes unless under pressure."),
        PlayerConfig(role="STR", name="Fox",
                     system_prompt="Stay high and wide. Attack the space behind the "
                                   "fullback and finish with the first touch."),
    ],
)
