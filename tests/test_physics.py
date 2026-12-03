import math
import unittest

from agentic_football import AgentCommand, Team
from agentic_football.physics import World
from agentic_football.state import HALF_LENGTH, HALF_WIDTH, PENALTY_BOX_LENGTH


class PhysicsTests(unittest.TestCase):
    def make_world(self):
        return World([Team(name="A", side="home"), Team(name="B", side="away")],
                     seed=1)

    def test_ball_decelerates_and_stops(self):
        world = self.make_world()
        world.ball.pos = [0.0, 0.0]
        world.ball.vel = [10.0, 0.0]
        for i in range(200):
            world.step(0.02, {}, i * 0.02)
        self.assertLess(math.hypot(*world.ball.vel), 0.2)
        self.assertGreater(world.ball.pos[0], 5.0)

    def test_goal_event_and_kickoff_reset(self):
        world = self.make_world()
        world.freeze_until = 0.0
        world.ball.pos = [HALF_LENGTH - 1.0, 1.0]
        world.ball.vel = [18.0, 0.0]
        world.ball.owner = None
        world.ball.shield_until = 0.0
        events = world.step(0.1, {}, 0.0)
        goals = [e for e in events if e["type"] == "GOAL"]
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0]["team"], "home")
        # Kickoff restarts with the conceding side in possession at centre.
        self.assertIn(world.ball.owner, world.players)
        self.assertEqual(world.players[world.ball.owner].team, "away")
        self.assertLess(math.hypot(*world.ball.pos), 10.0)

    def test_ball_is_claimed_by_nearest_player(self):
        world = self.make_world()
        player = world.players["H4"]
        world.ball.pos = list(player.pos)
        world.ball.vel = [0.0, 0.0]
        world.ball.owner = None
        world.ball.shield_until = 0.0
        world.step(1 / 60, {}, 1.0)
        self.assertEqual(world.ball.owner, "H4")
        self.assertTrue(player.has_ball)

    def test_goalkeeper_stays_in_box(self):
        world = self.make_world()
        world.freeze_until = 0.0
        command = AgentCommand.parse(
            {"type": "MOVE_TO", "target": [0, 33], "rationale": "wander"})
        for i in range(400):
            world.step(1 / 60, {"H0": command}, i / 60)
        keeper = world.players["H0"]
        self.assertLessEqual(keeper.pos[0], -HALF_LENGTH + PENALTY_BOX_LENGTH + 0.01)
        self.assertLessEqual(abs(keeper.pos[1]), 10.0)

    def test_pass_kick_sends_ball_towards_teammate(self):
        world = self.make_world()
        world.freeze_until = 0.0
        passer = world.players["H4"]
        world.ball.owner = passer.id
        passer.has_ball = True
        command = AgentCommand.parse(
            {"type": "PASS", "target_player_id": "H3", "power": 0.8,
             "rationale": "find mid"})
        events = world.step(1 / 60, {"H4": command}, 1.0)
        self.assertTrue(any(e["type"] == "PASS" for e in events))
        self.assertIsNone(world.ball.owner)
        mate = world.players["H3"]
        dx, dy = mate.pos[0] - passer.pos[0], mate.pos[1] - passer.pos[1]
        self.assertGreater(world.ball.vel[0] * dx + world.ball.vel[1] * dy, 0)

    def test_dribbled_ball_can_score(self):
        world = self.make_world()
        world.freeze_until = 0.0
        carrier = world.players["H4"]
        carrier.pos = [52.0, 0.0]
        carrier.facing = 0.0
        world.ball.owner = carrier.id
        world.ball.pos = [52.62, 0.0]
        world.ball.last_touch = carrier.id
        events = world.step(1 / 60, {}, 1.0)
        goals = [e for e in events if e["type"] == "GOAL"]
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0]["team"], "home")

    def test_touchline_restart_is_on_correct_axis(self):
        world = self.make_world()
        world.freeze_until = 0.0
        world.ball.pos = [0.0, HALF_WIDTH + 0.5]  # beyond the touchline in y
        world.ball.vel = [0.0, 3.0]
        world.ball.last_touch = "H4"
        world.ball.shield_until = 0.0
        events = world.step(1 / 60, {}, 1.0)
        # Ball bounces off the touchline instead of going out
        restart = [e for e in events if e["type"] == "RESTART"]
        self.assertEqual(len(restart), 0)
        # Ball should have bounced and returned into play
        self.assertLess(abs(world.ball.pos[1]), HALF_WIDTH)
        self.assertLess(world.ball.vel[1], 0)  # velocity reversed

    def test_ball_never_leaves_the_field(self):
        world = self.make_world()
        world.freeze_until = 0.0
        world.ball.owner = None
        world.ball.shield_until = 99.0  # nobody claims it during the test
        for step in range(600):
            if step % 20 == 0:
                angle = (step % 360) * 0.1
                world.ball.vel = [35.0 * math.cos(angle),
                                  35.0 * math.sin(angle)]
            world.step(1 / 60, {}, step / 60)
            self.assertLessEqual(abs(world.ball.pos[0]), HALF_LENGTH)
            self.assertLessEqual(abs(world.ball.pos[1]), HALF_WIDTH)

    def test_corner_bounce_handles_both_axes(self):
        world = self.make_world()
        world.freeze_until = 0.0
        world.ball.owner = None
        world.ball.pos = [HALF_LENGTH + 2.0, HALF_WIDTH + 2.0]
        world.ball.vel = [20.0, 20.0]
        world.ball.shield_until = 99.0
        events = world.step(1 / 60, {}, 1.0)
        self.assertFalse(any(e["type"] in {"GOAL", "RESTART"} for e in events))
        self.assertLessEqual(abs(world.ball.pos[0]), HALF_LENGTH)
        self.assertLessEqual(abs(world.ball.pos[1]), HALF_WIDTH)
        self.assertLess(world.ball.vel[0], 0)
        self.assertLess(world.ball.vel[1], 0)

    def test_formations_are_mirrored_between_teams(self):
        world = self.make_world()
        positions = world.start_positions()
        for home_id, away_id in zip(
                [p for p in positions if p.startswith("H")],
                [p for p in positions if p.startswith("A")]):
            self.assertAlmostEqual(positions[home_id][0],
                                   -positions[away_id][0], places=5)
            self.assertAlmostEqual(positions[home_id][1],
                                   positions[away_id][1], places=5)

    def test_world_snapshot_is_independent(self):
        world = self.make_world()
        snapshot = world.to_state(t=1, duration=10, tick=1,
                                  score={"home": 0, "away": 0},
                                  coach={"home": "", "away": ""})
        snapshot.players["H4"].pos[0] = 999
        self.assertNotEqual(world.players["H4"].pos[0], 999)


if __name__ == "__main__":
    unittest.main()
