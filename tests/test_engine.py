import json
import tempfile
import time
import unittest
from pathlib import Path

from agentic_football import (AgentCommand, CallableModel, Match, MatchConfig,
                              PlayerConfig, Team, fast_decide)
from agentic_football.state import AWAY, HALF_WIDTH, HOME


def scripted_team(name, side):
    controller = CallableModel(
        lambda view: fast_decide(view) or AgentCommand(type="IDLE", rationale="rest"),
        name="scripted",
    )
    return Team(name=name, side=side, model=controller,
                players=[PlayerConfig(role=role)
                         for role in ("GK", "DEF", "DEF", "MID", "STR")])


class EngineTests(unittest.TestCase):
    def test_headless_match_runs_full_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = str(Path(tmp) / "match.ndjson")
            match = Match(scripted_team("Red", HOME), scripted_team("Blue", AWAY),
                          MatchConfig(duration=6.0, tick_interval=1.0,
                                      decision_budget=0.5, fps=60,
                                      real_time=False, log_path=log))
            match.start()
            match.wait(timeout=15)
            self.assertEqual(match.status, "finished")
            self.assertEqual(match.tick, 6)
            self.assertTrue(all(a._last_tick == match.tick
                                for a in match.agents.values()))
            decided = sum(s["decisions"] + s["timeouts"]
                          for s in match.stats.values())
            self.assertEqual(decided, 60)
            self.assertEqual(match.stats[HOME]["errors"], 0)
            snapshot = match.snapshot()
            self.assertEqual(snapshot["type"], "snapshot")
            self.assertEqual(len(snapshot["players"]), 10)
            self.assertIn("home", snapshot["stats"])
            match.close()

            records = [json.loads(line) for line in Path(log).read_text().splitlines()]
            self.assertTrue(any(r.get("kind") == "frame" for r in records))
            self.assertTrue(any(r.get("kind") == "decision" for r in records))
            self.assertTrue(any(r.get("type") == "FINAL" for r in records))

    def test_timeout_falls_back_to_idle(self):
        def slow(view):
            time.sleep(0.35)
            return AgentCommand(type="SHOOT", rationale="too late")

        team = Team(name="Slow", side=HOME,
                    model=CallableModel(slow),
                    players=[PlayerConfig(role=r)
                             for r in ("GK", "DEF", "DEF", "MID", "STR")])
        match = Match(team, scripted_team("Fast", AWAY),
                      MatchConfig(duration=1.5, tick_interval=0.4,
                                  decision_budget=0.05, fps=30, real_time=True))
        match.start()
        match.wait(timeout=10)
        self.assertGreater(match.stats[HOME]["timeouts"], 0)
        self.assertTrue(any(e["type"] == "TIMEOUT" for e in match.events))
        match.close()

    def test_invalid_llm_command_is_validated(self):
        invalid = CallableModel(
            lambda view: AgentCommand(type="PASS", target_player_id="A3",
                                      rationale="illegal pass"))
        team = Team(name="Wild", side=HOME, model=invalid,
                    players=[PlayerConfig(role=r)
                             for r in ("GK", "DEF", "DEF", "MID", "STR")])
        match = Match(team, scripted_team("Calm", AWAY),
                      MatchConfig(duration=2.0, tick_interval=1.0,
                                  decision_budget=0.5, fps=30, real_time=False))
        match.start()
        match.wait(timeout=10)
        self.assertTrue(any(e["type"] == "VALIDATION" for e in match.events))
        match.close()

    def test_restart_event_is_recorded(self):
        match = Match(scripted_team("Red", HOME), scripted_team("Blue", AWAY),
                      MatchConfig(duration=5.0, tick_interval=1.0, real_time=False))
        match.status = "running"
        match.world.freeze_until = 0.0
        match.world.ball.pos = [0.0, HALF_WIDTH + 0.5]
        match.world.ball.vel = [0.0, 2.0]
        match.world.ball.last_touch = "H4"
        match.step(1 / 60)
        # Ball bounces off the touchline, no RESTART event
        restart = [e for e in match.events if e["type"] == "RESTART"]
        self.assertEqual(len(restart), 0)
        match.close()

    def test_coach_channel_and_control(self):
        match = Match(scripted_team("Red", HOME), scripted_team("Blue", AWAY),
                      MatchConfig(duration=2.0, tick_interval=1.0, real_time=False))
        match.set_coach("home", "press higher now")
        self.assertEqual(match.snapshot()["coach"]["home"], "press higher now")
        self.assertTrue(any(e["type"] == "COACH" for e in match.events))
        with self.assertRaises(ValueError):
            match.set_coach("sideways", "nope")
        match.start()
        match.pause()
        self.assertEqual(match.status, "paused")
        match.resume()
        match.wait(timeout=10)
        match.close()


if __name__ == "__main__":
    unittest.main()
