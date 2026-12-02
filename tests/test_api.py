import unittest
from pathlib import Path

from agentic_football import (Agent, AgentCommand, AgentMemory, CallableModel,
                              GameState, PlayerConfig, Team)
from agentic_football.state import BallState, PlayerState

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def state():
    return GameState(
        t=5.0, duration=120, tick=3,
        players={
            "H4": PlayerState("H4", "home", 4, "STR", [10, 0], [1, 0], has_ball=True),
            "H3": PlayerState("H3", "home", 3, "MID", [2, 3], [0, 0]),
            "A2": PlayerState("A2", "away", 2, "DEF", [18, 0], [0, 0]),
        },
        ball=BallState([10.6, 0], [1, 0], "H4"),
        coach={"home": "press high", "away": ""},
    )


class AgentApiTests(unittest.TestCase):
    def test_structured_output_with_callable_model(self):
        seen = {}

        def controller(view):
            seen.update(view)
            return AgentCommand(type="SHOOT", target=[52.5, 0], rationale="strike")

        agent = Agent(model=CallableModel(controller),
                      system_prompt="You are a striker.", player_id="H4")
        command = agent.structured_output(AgentCommand, state())
        self.assertEqual(command.type.value, "SHOOT")
        self.assertEqual(seen["you"]["id"], "H4")
        self.assertEqual(seen["coach"], "press high")
        self.assertEqual(len(seen["opp"]), 1)
        self.assertEqual(agent.memory.render(), ["SHOOT: strike"])

    def test_tools_are_injected_and_memory_remembered(self):
        def nearest_opponent(view):
            return min((abs(o["x"] - view["you"]["x"]) for o in view["opp"]),
                       default=None)

        seen = {}

        def controller(view):
            seen.update(view)
            return {"type": "DRIBBLE", "rationale": "carry"}

        agent = Agent(model=CallableModel(controller), player_id="H4",
                      tools=[nearest_opponent], memory=AgentMemory(max_items=2))
        agent.memory.remember("MOVE_TO: earlier note")
        agent.structured_output(AgentCommand, state())
        self.assertEqual(seen["analysis"]["nearest_opponent"], 8)
        self.assertIn("recent_notes", seen)

    def test_model_can_be_swapped_via_api(self):
        agent = Agent(model=CallableModel(lambda view: {"type": "IDLE",
                                                        "rationale": "first"}),
                      player_id="H4")
        agent.set_model(CallableModel(lambda view: {"type": "PASS",
                                                    "rationale": "second"},
                                      name="swapped"))
        command = agent.structured_output(AgentCommand, state())
        self.assertEqual(command.type.value, "PASS")
        self.assertEqual(agent.model.name, "swapped")


class TeamLoadingTests(unittest.TestCase):
    def test_load_example_teams(self):
        crimson = Team.from_file(EXAMPLES / "crimson_rovers.py")
        blue = Team.from_file(EXAMPLES / "blue_bandits.py")
        hybrid = Team.from_file(EXAMPLES / "hybrid_team.py")
        python_xi = Team.from_file(EXAMPLES / "python_team.py")
        self.assertEqual(crimson.name, "Crimson Rovers")
        self.assertEqual(blue.side, "away")
        self.assertTrue(hybrid.players[0].fast_rules)
        self.assertEqual(len(python_xi.players), 5)

    def test_bind_assigns_ids_and_agents(self):
        team = Team.from_file(EXAMPLES / "python_team.py").bind("home")
        self.assertEqual(set(team.agents), {"H0", "H1", "H2", "H3", "H4"})
        self.assertEqual(team.agents["H4"].model.name, "python-callable")

    def test_positions_are_mirrored_for_away(self):
        home = Team(name="H", side="home").bind("home")
        away = Team(name="A", side="away").bind("away")
        self.assertLess(home.start_positions()["H0"][0], 0)
        self.assertGreater(away.start_positions()["A0"][0], 0)

    def test_player_config_model(self):
        from agentic_football import OllamaModel

        model = OllamaModel("lfm3:latest", host="http://localhost:1", timeout=0.2)
        config = PlayerConfig(role="STR", model=model)
        self.assertEqual(config.model.model, "lfm3:latest")
        self.assertEqual(model.name, "ollama/lfm3:latest")


if __name__ == "__main__":
    unittest.main()
