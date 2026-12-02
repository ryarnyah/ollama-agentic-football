import unittest

from agentic_football import AgentCommand, CommandType, GameState, PlayerState
from agentic_football.commands import validate_command
from agentic_football.state import BallState, HALF_LENGTH, GOAL_HALF_WIDTH


def make_state(has_ball=False, owner=None, gid="H4"):
    players = {
        "H0": PlayerState("H0", "home", 0, "GK", [-48, 0], [0, 0]),
        "H3": PlayerState("H3", "home", 3, "MID", [5, 4], [0, 0]),
        "H4": PlayerState("H4", "home", 4, "STR", [10, 0], [0, 0], has_ball=has_ball),
        "A0": PlayerState("A0", "away", 0, "GK", [48, 0], [0, 0]),
        "A2": PlayerState("A2", "away", 2, "DEF", [14, 1], [0, 0]),
    }
    ball = BallState([10.5, 0], [0, 0], owner=owner)
    return GameState(t=10, duration=120, tick=5, home_score=1,
                     players=players, ball=ball), gid


class CommandParsingTests(unittest.TestCase):
    def test_aliases_and_enum_normalisation(self):
        cmd = AgentCommand.parse({"commandType": "shoot", "rationale": "now"})
        self.assertEqual(cmd.type, CommandType.SHOOT)

    def test_markdown_fenced_json(self):
        raw = '```json\n{"type": "PASS", "target_player_id": "H3", "rationale": "ok"}\n```'
        cmd = AgentCommand.parse(raw)
        self.assertEqual(cmd.type, CommandType.PASS)
        self.assertEqual(cmd.target_player_id, "H3")

    def test_list_of_commands(self):
        cmd = AgentCommand.parse([{"type": "IDLE", "rationale": "rest"}])
        self.assertEqual(cmd.type, CommandType.IDLE)

    def test_garbage_becomes_idle(self):
        cmd = AgentCommand.parse("I think I should pass")
        self.assertEqual(cmd.type, CommandType.IDLE)
        self.assertIn("parse", cmd.rationale)

    def test_target_dict_coercion_and_limits(self):
        cmd = AgentCommand.parse({"type": "MOVE_TO", "target": {"x": 1, "y": 2},
                                  "power": 5, "rationale": "w" * 200})
        self.assertEqual(cmd.target, (1.0, 2.0))
        self.assertLessEqual(cmd.power, 1.0)
        self.assertLessEqual(len(cmd.rationale), 90)

    def test_schema_is_flat(self):
        schema = AgentCommand.json_schema()
        self.assertNotIn("$ref", str(schema))
        self.assertIn("MOVE_TO", schema["properties"]["type"]["enum"])


class ValidationTests(unittest.TestCase):
    def test_pass_without_possession_is_repaired(self):
        state, pid = make_state()
        result = validate_command(AgentCommand(type="PASS", target_player_id="H3"),
                                  state, pid)
        self.assertEqual(result.command.type, CommandType.PRESS_BALL)
        self.assertTrue(result.adjusted)

    def test_invalid_pass_target_is_repaired(self):
        state, pid = make_state(has_ball=True, owner="H4")
        result = validate_command(
            AgentCommand(type="PASS", target_player_id="A2"), state, pid)
        self.assertEqual(result.command.type, CommandType.PASS)
        self.assertEqual(result.command.target_player_id, "H3")
        self.assertTrue(result.adjusted)

    def test_shot_aim_is_clamped_to_goal(self):
        state, pid = make_state(has_ball=True, owner="H4")
        result = validate_command(
            AgentCommand(type="SHOOT", target=[0, 30], power=0.8), state, pid)
        self.assertEqual(result.command.target[0], HALF_LENGTH)
        self.assertLessEqual(abs(result.command.target[1]), GOAL_HALF_WIDTH)

    def test_gk_distribute_for_outfield_is_repaired(self):
        state, pid = make_state(has_ball=True, owner="H4")
        result = validate_command(
            AgentCommand(type="GK_DISTRIBUTE", target_player_id="H3"), state, pid)
        self.assertEqual(result.command.type, CommandType.PASS)

    def test_valid_command_untouched(self):
        state, pid = make_state(has_ball=True, owner="H4")
        cmd = AgentCommand(type="DRIBBLE", target=[20, 0], rationale="go")
        result = validate_command(cmd, state, pid)
        self.assertFalse(result.adjusted)
        self.assertEqual(result.command.target, (20.0, 0.0))


if __name__ == "__main__":
    unittest.main()
