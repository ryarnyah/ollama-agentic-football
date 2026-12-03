import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from agentic_football import (
    Agent, AgentCommand, AgentMemory, CallableModel, Match, MatchConfig,
    OllamaModel, PlayerConfig, Team, formation_slots, parse_formation,
)
from agentic_football.cli import _resolve_settings, build_parser
from agentic_football.config import (
    load_config, match_config_from_mapping, merge_layers,
    model_kwargs_from_mapping,
)
from agentic_football.server import create_app
from agentic_football.state import AWAY, HOME, BallState, GameState, PlayerState


class ModelConfigTests(unittest.TestCase):
    def test_explicit_knobs_override_options(self):
        model = OllamaModel("lfm3:latest", options={"temperature": 0.9,
                                                    "num_predict": 12},
                            temperature=0.2, top_p=0.8, timeout=4.0,
                            think=True)
        self.assertEqual(model.options["temperature"], 0.2)
        self.assertEqual(model.options["num_predict"], 12)
        self.assertEqual(model.options["top_p"], 0.8)
        self.assertEqual(model.timeout, 4.0)
        self.assertTrue(model.think)

    def test_config_and_overrides_are_copy_safe(self):
        model = OllamaModel("lfm3:latest", temperature=0.1, timeout=2.0)
        clone = model.with_overrides(name="other", temperature=0.7)
        self.assertEqual(clone.model, "other")
        self.assertEqual(clone.options["temperature"], 0.7)
        self.assertEqual(model.model, "lfm3:latest")
        self.assertEqual(model.options["temperature"], 0.1)
        data = model.config()
        self.assertEqual(data["name"], "lfm3:latest")
        self.assertIn("options", data)

    def test_invalid_timeout_rejected(self):
        with self.assertRaises(ValueError):
            OllamaModel("lfm3:latest", timeout=0)


class MemoryAndAgentTests(unittest.TestCase):
    def test_memory_can_be_limited_or_disabled(self):
        memory = AgentMemory(max_items=2)
        for i in range(4):
            memory.remember(f"note {i}")
        self.assertEqual(memory.render(), ["note 2", "note 3"])
        memory.configure(max_items=0)
        memory.remember("ignored")
        self.assertEqual(memory.render(), [])
        memory.configure(max_items=3, enabled=True)
        self.assertTrue(memory.enabled)

    def test_dynamic_prompt_uses_live_state(self):
        seen = {}

        def controller(view):
            seen.update(view)
            return {"type": "SHOOT", "rationale": "strike"}

        agent = Agent(model=CallableModel(controller), player_id="H4",
                      role="STR",  memory=AgentMemory(max_items=2))
        agent.set_tactics("press high from the front")
        view = GameState(t=5, duration=120, tick=1, players={
            "H4": PlayerState("H4", HOME, 4, "STR", [20, 0], [0, 0],
                              has_ball=True),
            "H3": PlayerState("H3", HOME, 3, "MID", [5, 1], [0, 0]),
            "A4": PlayerState("A4", AWAY, 4, "STR", [20, 0], [0, 0]),
        }, ball=BallState([11, 0], [0, 0], owner="H4"),
            home_score=1, away_score=0,
            stats={"home": {"shots": 1, "passes": 4, "timeouts": 0}})
        agent.structured_output(AgentCommand, view)
        self.assertEqual(seen["current_player"], "H4")
        self.assertEqual(seen["team_id"], "home")
        self.assertEqual(seen["game_time"], 5.0)
        self.assertEqual(seen["ball"]["x"], 11.0)
        self.assertEqual(len(seen["players"]), 3)
        self.assertEqual(seen["stats"]["shots"], 1)
        self.assertEqual(seen["score"], {"us": 1, "them": 0})
        self.assertEqual(seen["tactics"], "press high from the front")
        prompt = agent.last_prompt
        for token in ("H4", "STR", "team home", "GAME:", "SCORE:", "BALL:",
                      "POSITIONS:", "STATS:", "SHOOT NOW"):
            self.assertIn(token, prompt)
        self.assertEqual(agent.config()["role"], "STR")

    def test_custom_prompt_fn(self):
        agent = Agent(model=CallableModel(lambda view: {"type": "IDLE",
                                                        "rationale": "hold"}),
                      player_id="H4", role="MID",
                      prompt_fn=lambda view: "CUSTOM PROMPT FROM CODE")
        agent.structured_output(AgentCommand, {"ball": {"x": 0, "y": 0}})
        self.assertEqual(agent.last_prompt, "CUSTOM PROMPT FROM CODE")

    def test_tick_is_recorded_for_debug_logs(self):
        agent = Agent(model=CallableModel(lambda view: {"type": "IDLE",
                                                        "rationale": "hold"}),
                      player_id="H0")
        self.assertIsNone(agent._last_tick)
        self.assertEqual(agent.set_tick(7)._last_tick, 7)

    def test_callable_system_prompt(self):
        agent = Agent(model=CallableModel(lambda view: {"type": "IDLE",
                                                        "rationale": "hold"}),
                      system_prompt=lambda view: (
                          f"KEEPER: ball at {view['ball']['x']}, "
                          f"score {view['score']['us']}-{view['score']['them']}"),
                      player_id="H0", role="GK")
        view = GameState(t=2, duration=120, tick=1,
                         players={"H0": PlayerState("H0", HOME, 0, "GK", [-50, 0], [0, 0])},
                         ball=BallState([3.0, 0], [0, 0]))
        command = agent.structured_output(AgentCommand, view)
        self.assertEqual(command.type.value, "IDLE")
        self.assertIn("KEEPER: ball at 3.0, score 0-0", agent.last_prompt)
        self.assertIn("<callable:", agent.config()["system_prompt"])


class ConfigFileTests(unittest.TestCase):
    def test_json_and_toml_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "cfg.json"
            json_path.write_text(json.dumps({
                "match": {"budget": 3, "tick": 6},
                "model": {"temperature": 0.4, "timeout": 2},
                "agent": {"memory": 2},
            }))
            data = load_config(json_path)
            self.assertEqual(match_config_from_mapping(data["match"]).decision_budget, 3)
            self.assertEqual(model_kwargs_from_mapping(data["model"])["temperature"], 0.4)
            toml_path = Path(tmp) / "cfg.toml"
            toml_path.write_text('[match]\nbudget = 9\n[model]\ntemperature = 0.1\n')
            toml = load_config(toml_path)
            self.assertEqual(toml["match"]["budget"], 9)

    def test_merge_layers_precedence(self):
        merged = merge_layers(
            {"model": {"temperature": 0.1, "timeout": 1}},
            {"model": {"temperature": 0.9, "name": None}},
        )
        self.assertEqual(merged["model"]["temperature"], 0.9)
        self.assertEqual(merged["model"]["timeout"], 1)
        self.assertNotIn("name", merged["model"])

    def test_cli_settings_resolution(self):
        parser = build_parser()
        args = parser.parse_args([
            "play", "--budget", "2", "--temperature", "0.5",
            "--formation-home", "1-1-2", "--memory", "0",
        ])
        settings = _resolve_settings(args)
        self.assertEqual(settings["match"]["_match_config"].decision_budget, 2)
        self.assertEqual(settings["model"]["temperature"], 0.5)
        self.assertEqual(settings["model"]["timeout"], 2)
        self.assertEqual(settings["paths"]["formation_home"], "1-1-2")
        self.assertEqual(settings["agent"]["memory"], 0)


class FormationTests(unittest.TestCase):
    def test_parse_and_slots(self):
        self.assertEqual(parse_formation("1-1-2"), (1, 1, 2))
        slots = formation_slots("1-1-2")
        self.assertEqual([slot[0] for slot in slots],
                         ["GK", "DEF", "MID", "STR", "STR"])
        self.assertEqual(len(slots), 5)

    def test_invalid_formation(self):
        with self.assertRaises(ValueError):
            parse_formation("1-1-3")
        with self.assertRaises(ValueError):
            parse_formation("circle")

    def test_team_uses_formation(self):
        team = Team(name="Test", formation="1-2-1").bind(HOME)
        self.assertEqual([p.role for p in team.players],
                         ["GK", "DEF", "MID", "MID", "STR"])
        self.assertEqual(len(team.start_positions()), 5)


class RuntimeConfigTests(unittest.TestCase):
    def make_match(self):
        model = OllamaModel("lfm3:latest", timeout=2.0, temperature=0.1)
        teams = [Team(name=n, side=s, model=model,
                      players=[PlayerConfig(role=r) for r in
                               ("GK", "DEF", "DEF", "MID", "STR")])
                 for n, s in (("A", HOME), ("B", AWAY))]
        return Match(teams[0], teams[1], MatchConfig())

    def test_configure_updates_everything(self):
        match = self.make_match()
        result = match.configure(
            budget=2.5, tick=1.5, timeout=1.25, temperature=0.8,
            memory=0, fast_threshold=0.7, 
            fast_rules=True,
        )
        self.assertEqual(result["budget"], 2.5)
        self.assertEqual(result["tick"], 1.5)
        self.assertEqual(result["temperature"], 0.8)
        self.assertEqual(result["memory"], 0)
        self.assertFalse(result["memory_enabled"])

    def test_http_config_and_formation_endpoints(self):
        self.assertEqual(agent.model.timeout, 1.25)
        self.assertEqual(agent.model.options["temperature"], 0.8)
        self.assertFalse(agent.memory.enabled)
        self.assertEqual(agent.memory.max_items, 0)
        self.assertTrue(match.snapshot()["config"]["budget"] == 2.5)
        match.close()

    def test_http_config_and_formation_endpoints(self):
        match = self.make_match()
        with TestClient(create_app(match)) as client:
            response = client.post("/api/config", json={
                "budget": 3.0, "temperature": 0.3, "memory": 4,
                "fast_threshold": 0.6,
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["budget"], 3.0)
            self.assertEqual(client.get("/api/config").json()["temperature"], 0.3)
            response = client.post("/api/formation", json={
                "team": "home", "formation": "1-1-2"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["formations"]["home"], "1-1-2")
            response = client.post("/api/tactics", json={
                "team": "away", "tactics": "counter attack"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(match.tactics[AWAY], "counter attack")
            response = client.post("/api/config", json={"nonsense": 1})
            self.assertEqual(response.status_code, 400)
        match.close()


if __name__ == "__main__":
    unittest.main()
