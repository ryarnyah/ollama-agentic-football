"""Deterministic 2D match physics at a fixed 60 Hz timestep.

Units are metres, seconds and m/s. Nothing here calls an LLM: the engine feeds
one validated AgentCommand per player per step and this module resolves it into
movement, kicks, possession and goals.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .commands import AgentCommand, CommandType
from .state import (
    ATTACK_DIR,
    AWAY,
    GOAL_BOX_LENGTH,
    GOAL_HALF_WIDTH,
    HALF_LENGTH,
    HALF_WIDTH,
    PENALTY_BOX_LENGTH,
    BallState,
    GameState,
    HOME,
    PlayerState,
)
from .team import formation_slots

KICK_TYPES = {CommandType.PASS, CommandType.SHOOT, CommandType.CLEAR,
              CommandType.GK_DISTRIBUTE}

BALL_RADIUS = 0.11
WALL_RESTITUTION = 0.5   # normal component after a bounce
WALL_FRICTION = 0.65     # tangential component loses speed to the surface
X_LIMIT = HALF_LENGTH - BALL_RADIUS
Y_LIMIT = HALF_WIDTH - BALL_RADIUS


@dataclass
class Ball:
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0])
    vel: list[float] = field(default_factory=lambda: [0.0, 0.0])
    owner: str | None = None
    last_touch: str | None = None
    kicker: str | None = None
    shield_until: float = 0.0


@dataclass
class Player(PlayerState):
    target: list[float] = field(default_factory=lambda: [0.0, 0.0])
    intent: str = "IDLE"


def _unit(dx: float, dy: float) -> tuple[float, float]:
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 0.0, 0.0
    return dx / length, dy / length


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class World:
    """The pitch, its occupants, and the laws of motion."""

    def __init__(self, teams: list[Any], *, seed: int = 7,
                 tackle_speed_threshold: float = 6.0,
                 tackle_distance_threshold: float = 5.0) -> None:
        self.formations = {team.side: getattr(team, "formation", "2-1-1")
                           for team in teams}
        self.players: dict[str, Player] = {}
        self.ball = Ball()
        self.rng = random.Random(seed)
        self.t = 0.0
        self.freeze_until = 0.0
        self.phase = "kickoff"
        self.tackle_speed_threshold = tackle_speed_threshold
        self.tackle_distance_threshold = tackle_distance_threshold
        self.last_tackle_t = -10.0   # cooldown so possession cannot flip each frame
        self.stats = {
            team.side: {"shots": 0, "passes": 0, "tackles": 0, "possession": 0.0, "staminaAvg": 0.0}
            for team in teams
        }
        self.names = {team.side: team.name for team in teams}
        for team in teams:
            for pid, (x, y) in team.start_positions().items():
                config = next(p for p in team.players if p.id == pid)
                self.players[pid] = Player(
                    id=pid, team=team.side, number=config.number,
                    role=config.role, pos=[x, y], vel=[0.0, 0.0],
                    facing=0.0 if team.side == HOME else math.pi,
                )

    # -------- public API -------------------------------------------------

    def step(self, dt: float, commands: dict[str, AgentCommand], t: float) -> list[dict[str, Any]]:
        """Advance one physics frame. Returns events produced this frame."""
        self.t = t
        events: list[dict[str, Any]] = []

        if t < self.freeze_until:
            for player in self.players.values():
                player.vel[0] *= 0.82
                player.vel[1] *= 0.82
            self._attach_ball()
            return events

        self.phase = "play"

        # 1. Translate commands into movement intents.
        for pid, player in self.players.items():
            command = commands.get(pid, AgentCommand())
            player.intent = command.type.value
            player.target = list(self._intent_target(player, command))

        # 2. Move players, drain/recover stamina.
        for player in self.players.values():
            self._move_player(player, dt, player.intent)

        # 3. Keep bodies from overlapping.
        self._separate_players()

        # 4. Execute kicks (after movement, before ball integration).
        for pid, player in self.players.items():
            command = commands.get(pid)
            if (command and command.type in KICK_TYPES and player.has_ball
                    and player.stamina > 0.0):
                self._kick(player, command, events)

        # 5. Integrate ball, handle walls/goals/restarts.
        self._step_ball(dt, events)

        # 6. Possession is claimed by the closest able player.
        self._claim_ball(events)

        # 7. Mirror ball ownership into player state for the agents and UI.
        for player in self.players.values():
            player.has_ball = self.ball.owner == player.id
        self._attach_ball()

        # 8. Accumulate possession time for stats.
        if self.ball.owner:
            self.stats[self.players[self.ball.owner].team]["possession"] += dt
        # Accumulate stamina for average calculation.
        for team_side in (HOME, AWAY):
            team_players = [p for p in self.players.values() if p.team == team_side]
            if team_players:
                avg = sum(p.stamina for p in team_players) / len(team_players)
                self.stats[team_side]["staminaAvg"] = round(
                    (self.stats[team_side].get("staminaAvg", 0) * (self.t - dt) + avg * dt) / self.t, 3
                ) if self.t > 0 else avg
        return events

    def to_state(self, *, t: float, duration: float, tick: int,
                 score: dict[str, int], coach: dict[str, str],
                 tactics: dict[str, str] | None = None,
                 stats: dict[str, Any] | None = None) -> GameState:
        """Fresh snapshot — safe to hand to ten concurrent threads."""
        return GameState(
            t=t, duration=duration, tick=tick,
            home_score=score[HOME], away_score=score[AWAY],
            phase=self.phase,
            players={pid: PlayerState(
                id=p.id, team=p.team, number=p.number, role=p.role,
                pos=list(p.pos), vel=list(p.vel), stamina=p.stamina,
                facing=p.facing, has_ball=p.has_ball, command=p.command,
                rationale=p.rationale, last_latency=p.last_latency,
                timed_out=p.timed_out,
            ) for pid, p in self.players.items()},
            ball=BallState(pos=list(self.ball.pos), vel=list(self.ball.vel),
                           owner=self.ball.owner, last_touch=self.ball.last_touch),
            coach=dict(coach),
            tactics=dict(tactics or {}),
            stats=dict(stats or {}),
        )

    def reset(self) -> None:
        self.ball = Ball()
        self.t = 0.0
        self.freeze_until = 0.0
        self.last_tackle_t = -10.0
        self.phase = "kickoff"
        for team_stats in self.stats.values():
            team_stats["possession"] = 0.0
        for player in self.players.values():
            player.vel = [0.0, 0.0]
            player.stamina = 1.0
            player.command = "IDLE"
            player.rationale = ""
            player.last_latency = 0.0
            player.timed_out = False
        positions = self.start_positions()
        for pid, (x, y) in positions.items():
            self.players[pid].pos = [x, y]

    # -------- intents & movement ----------------------------------------

    def start_positions(self) -> dict[str, tuple[float, float]]:
        # Stable formation slots without re-running Team.start_positions().
        result: dict[str, tuple[float, float]] = {}
        for team in (HOME, AWAY):
            team_players = sorted(pid for pid, p in self.players.items()
                                  if p.team == team)
            slots = formation_slots(self.formations.get(team, "2-1-1"))
            direction = ATTACK_DIR[team]
            for i, pid in enumerate(team_players):
                if i >= len(slots):
                    break
                _, sx, sy = slots[i]
                result[pid] = (direction * sx * HALF_LENGTH * 0.88,
                               sy * HALF_WIDTH * 0.82)
        return result

    def _intent_target(self, player: Player, command: AgentCommand) -> tuple[float, float]:
        """Movement target for a command.

        Keepers project that target onto their guard line: they shuffle
        laterally with the ball instead of wasting their slow speed chasing a
        lead point out of the box (which the box clamp blocks anyway).
        """
        target = self._raw_intent_target(player, command)
        if player.role == "GK" and command.type not in KICK_TYPES:
            direction = ATTACK_DIR[player.team]
            own_goal = -direction * HALF_LENGTH
            guard_x = own_goal + direction * 2.5
            # Predict where an incoming ball crosses the guard line and
            # shuffle there early.  PRESS_BALL's generic 0.18 s lead only
            # anticipates ~0.5 m laterally, too late for a corner-bound shot.
            vx, vy = self.ball.vel
            bx, by = self.ball.pos
            if vx * direction < -1e-3:          # moving toward our goal
                # Aim at where the ball will cross the goal line, not just
                # the guard line: committing early beats a late shuffle.
                eta = (own_goal - bx) / vx
                if 0.0 <= eta <= 4.0:
                    # Never chase a prediction outside the goal mouth.
                    target = (guard_x, _clamp(by + vy * eta, -GOAL_HALF_WIDTH,
                                              GOAL_HALF_WIDTH))
            target = (guard_x, _clamp(target[1], -9.0, 9.0))
        return target

    def _raw_intent_target(self, player: Player, command: AgentCommand) -> tuple[float, float]:
        ball = self.ball
        direction = ATTACK_DIR[player.team]
        target = command.target
        if command.type in {CommandType.MOVE_TO, CommandType.SPRINT}:
            return target or (ball.pos[0], ball.pos[1])
        if command.type is CommandType.DRIBBLE:
            if target is None:
                return (player.pos[0] + direction * 12.0, player.pos[1] * 0.6)
            return target
        if command.type is CommandType.PRESS_BALL:
            lead = 0.18 if ball.owner is None else 0.0
            return (ball.pos[0] + ball.vel[0] * lead,
                    ball.pos[1] + ball.vel[1] * lead)
        if command.type is CommandType.TACKLE:
            owner = ball.owner
            if owner and owner in self.players:
                return tuple(self.players[owner].pos)
            return (ball.pos[0], ball.pos[1])
        if command.type is CommandType.MARK:
            if target:
                return target
            opponents = [p for p in self.players.values() if p.team != player.team]
            if opponents:
                threat = min(opponents, key=lambda p: direction * p.pos[0])
                return (threat.pos[0] - direction * 1.6, threat.pos[1])
            return (player.pos[0], player.pos[1])
        if command.type is CommandType.INTERCEPT:
            if target:
                return target
            lead = min(1.4, math.dist(ball.pos, player.pos) / 12.0)
            return (ball.pos[0] + ball.vel[0] * lead,
                    ball.pos[1] + ball.vel[1] * lead)
        if command.type in KICK_TYPES:
            # Hold position while striking; follow-through comes from momentum.
            return (player.pos[0] + direction * 0.5, player.pos[1])
        return (player.pos[0], player.pos[1])  # IDLE

    def _move_player(self, player: Player, dt: float, intent: str) -> None:
        dx = player.target[0] - player.pos[0]
        dy = player.target[1] - player.pos[1]
        ux, uy = _unit(dx, dy)
        # One speed for every player.  Sprinting is an explicit choice that
        # costs stamina, not a hidden role bonus.
        base = 7.6
        # Speed scales with stamina: a tired player is genuinely slower, and
        # at zero stamina they cannot move at all.  Sprinting needs real gas
        # in the tank and its boost shrinks as stamina fades.
        exhausted = player.stamina <= 0.0
        max_speed = 0.0 if exhausted else base * (0.30 + 0.70 * player.stamina)
        sprinting = intent == "SPRINT" and player.stamina > 0.5
        tackling = intent == "TACKLE"
        if sprinting:
            max_speed *= (0.6 + 0.65 * player.stamina)  # 1.25x at full, less when tired
        elif tackling:
            max_speed *= 1.12
        distance_to_target = math.hypot(dx, dy)
        if distance_to_target < 0.35:
            ux = uy = 0.0
        accel = 9.0 * (0.65 + 0.35 * player.stamina)
        if sprinting:
            accel *= 1.5
        # Brake into the target using the distance needed to stop from the
        # current speed; a naive 1.2 m cut-off lets a sprinting keeper sail
        # past a corner-bound shot.
        speed_now = math.hypot(*player.vel)
        stopping_distance = speed_now ** 2 / (2.0 * accel)
        if distance_to_target <= stopping_distance + 0.3:
            max_speed = min(max_speed, speed_now * max(0.0, distance_to_target - 0.15) /
                            max(stopping_distance, 0.05))
        desired = (ux * max_speed, uy * max_speed)
        for axis in (0, 1):
            delta = _clamp(desired[axis] - player.vel[axis],
                           -accel * dt, accel * dt)
            player.vel[axis] += delta
        player.pos[0] += player.vel[0] * dt
        player.pos[1] += player.vel[1] * dt

        direction = ATTACK_DIR[player.team]
        if player.role == "GK":
            # Keep the keeper inside the six-yard box: only there does it get
            # the 1.6 m catch radius.  Roaming the whole penalty area meant a
            # fast shot (>15 m/s) could only be caught within 0.65 m.
            own_goal = -direction * HALF_LENGTH
            player.pos[0] = _clamp(
                player.pos[0],
                min(own_goal + direction * 1.0, own_goal + direction * GOAL_BOX_LENGTH),
                max(own_goal + direction * 1.0, own_goal + direction * GOAL_BOX_LENGTH),
            )
            player.pos[1] = _clamp(player.pos[1], -9.0, 9.0)
        player.pos[0] = _clamp(player.pos[0], -HALF_LENGTH + 0.3, HALF_LENGTH - 0.3)
        player.pos[1] = _clamp(player.pos[1], -HALF_WIDTH + 0.3, HALF_WIDTH - 0.3)

        speed = math.hypot(*player.vel)
        if speed > 0.35:
            player.facing = math.atan2(player.vel[1], player.vel[0])

        # Recovery happens when idle, moving slowly, or blocked (target behind
        # the player / jammed by another body): any situation where the player
        # is not really covering ground.  Hard running still drains stamina.
        intended_speed = math.hypot(*desired)
        blocked = distance_to_target > 0.35 and intended_speed < 0.5
        recovering = speed <= 2.0 or blocked
        if recovering:
            player.stamina = _clamp(player.stamina + 0.012 * dt, 0.0, 1.0)
        else:
            drain = 0.011 * (5.0 if sprinting else (2.5 if tackling else 1.0))
            player.stamina = _clamp(
                player.stamina - drain * dt * (speed / base) ** 2, 0.0, 1.0
            )

    def _separate_players(self) -> None:
        ids = list(self.players)
        min_distance = 0.95
        for i, first in enumerate(ids):
            a = self.players[first]
            for second in ids[i + 1:]:
                b = self.players[second]
                dx, dy = b.pos[0] - a.pos[0], b.pos[1] - a.pos[1]
                distance = math.hypot(dx, dy)
                if 1e-6 < distance < min_distance:
                    ux, uy = dx / distance, dy / distance
                    push = (min_distance - distance) * 0.5
                    a.pos[0] -= ux * push
                    a.pos[1] -= uy * push
                    b.pos[0] += ux * push
                    b.pos[1] += uy * push
                    relative = ((b.vel[0] - a.vel[0]) * ux +
                                (b.vel[1] - a.vel[1]) * uy)
                    if relative < 0:
                        a.vel[0] += ux * relative * 0.4
                        a.vel[1] += uy * relative * 0.4
                        b.vel[0] -= ux * relative * 0.4
                        b.vel[1] -= uy * relative * 0.4

    # -------- ball -------------------------------------------------------

    def _kick(self, player: Player, command: AgentCommand,
              events: list[dict[str, Any]]) -> None:
        ball = self.ball
        direction = ATTACK_DIR[player.team]
        target = command.target
        feet = [player.pos[0] + math.cos(player.facing) * 0.62,
                player.pos[1] + math.sin(player.facing) * 0.62]
        ball.pos = list(feet)
        if command.type in {CommandType.PASS, CommandType.GK_DISTRIBUTE}:
            mate = self.players.get(command.target_player_id or "")
            if mate is None or mate.team != player.team or mate.id == player.id:
                mates = [p for p in self.players.values()
                         if p.team == player.team and p.id != player.id]
                if not mates:
                    return
                mate = min(mates, key=lambda p: -direction * p.pos[0])
            lead = min(0.5, math.dist(player.pos, mate.pos) / 50.0)
            target = (mate.pos[0] + mate.vel[0] * lead,
                      mate.pos[1] + mate.vel[1] * lead)
            distance = math.dist(ball.pos, target)
            speed = _clamp(distance * 1.12, 8.0, 24.0) * (0.75 + 0.25 * command.power)
            jitter = self.rng.uniform(-0.018, 0.018)
            events.append({"type": "PASS", "team": player.team, "player": player.id,
                           "target": mate.id})
            self.stats[player.team]["passes"] += 1
        elif command.type is CommandType.SHOOT:
            if target is None:
                target = (direction * HALF_LENGTH, 0.0)
            distance = math.dist(ball.pos, target)
            speed = _clamp(26.0 + 7.0 * command.power - distance * 0.10, 18.0, 33.0)
            jitter = self.rng.uniform(-0.035, 0.035) * (1.0 + (1.0 - player.stamina))
            events.append({"type": "SHOT", "team": player.team, "player": player.id,
                           "x": round(target[0], 1), "y": round(target[1], 1)})
            self.stats[player.team]["shots"] += 1
        else:  # CLEAR
            target = target or (direction * HALF_LENGTH * 0.5,
                                player.pos[1] + 15.0)
            distance = max(10.0, math.dist(ball.pos, target))
            speed = _clamp(18.0 + 8.0 * command.power, 18.0, 27.0)
            jitter = self.rng.uniform(-0.05, 0.05)
            events.append({"type": "CLEAR", "team": player.team, "player": player.id})

        ux, uy = _unit(target[0] - feet[0], target[1] - feet[1])
        cosine, sine = math.cos(jitter), math.sin(jitter)
        rx = ux * cosine - uy * sine
        ry = ux * sine + uy * cosine
        ball.vel = [rx * speed, ry * speed]
        ball.owner = None
        ball.kicker = player.id
        ball.last_touch = player.id
        ball.shield_until = self.t + 0.32
        player.command = command.type.value
        player.rationale = command.rationale

    def _step_ball(self, dt: float, events: list[dict[str, Any]]) -> None:
        # Check the lines first: a dribbled ball can cross the goal line too.
        if self._check_lines(events):
            return
        ball = self.ball
        if ball.owner is not None:
            return
        speed = math.hypot(ball.vel[0], ball.vel[1])
        if speed > 1e-6:
            deceleration = (0.42 + 0.018 * speed) * dt
            new_speed = max(0.0, speed - deceleration)
            scale = new_speed / speed
            ball.vel[0] *= scale
            ball.vel[1] *= scale
            ball.pos[0] += ball.vel[0] * dt
            ball.pos[1] += ball.vel[1] * dt
        self._check_lines(events)

    def _check_lines(self, events: list[dict[str, Any]]) -> bool:
        """Keep the ball on the pitch: goals reset, every other line bounces.

        Returns True only when a goal restarted play. Both axes are handled in
        one pass so a corner shot can never leave the field for a frame.
        """
        ball = self.ball
        restarted = False

        if abs(ball.pos[0]) > HALF_LENGTH and \
                abs(ball.pos[1]) <= GOAL_HALF_WIDTH:
            scoring_team = HOME if ball.pos[0] > 0 else AWAY
            events.append({"type": "GOAL", "team": scoring_team,
                           "scorer": ball.last_touch})
            self._reset_kickoff(conceding=(
                AWAY if scoring_team == HOME else HOME))
            return True

        # Touchlines and the goal line outside the posts: always bounce.
        # Both the normal (restitution) and tangential (friction) components
        # lose energy so a rebound is noticeably slower than the approach.
        if abs(ball.pos[0]) > HALF_LENGTH:
            ball.pos[0] = math.copysign(HALF_LENGTH, ball.pos[0])
            ball.vel[0] = -ball.vel[0] * WALL_RESTITUTION
            ball.vel[1] *= WALL_FRICTION
        if abs(ball.pos[1]) > HALF_WIDTH:
            ball.pos[1] = math.copysign(HALF_WIDTH, ball.pos[1])
            ball.vel[1] = -ball.vel[1] * WALL_RESTITUTION
            ball.vel[0] *= WALL_FRICTION

        # Final invariant: even a driver-ball at high speed stays on the pitch.
        ball.pos[0] = _clamp(ball.pos[0], -X_LIMIT, X_LIMIT)
        ball.pos[1] = _clamp(ball.pos[1], -Y_LIMIT, Y_LIMIT)
        return restarted

    def _claim_ball(self, events: list[dict[str, Any]]) -> None:
        ball = self.ball
        if ball.owner is not None:
            # A tackle is the only way to take the ball off a carrier.  The
            # old early return made the tackle branch below unreachable, so
            # tackles were never registered.  A defender with TACKLE intent
            # within the tackle radius now wins the ball cleanly.
            carrier = self.players.get(ball.owner)
            if carrier is not None and self.t - self.last_tackle_t >= 1.0:
                tackler = next(
                    (p for p in self.players.values()
                     if p.team != carrier.team and p.intent == "TACKLE"
                     and math.dist(p.pos, carrier.pos) <= self.tackle_distance_threshold),
                    None,
                )
                if tackler is not None:
                    # Tackle success is not guaranteed: chance depends on stamina.
                    # Full stamina ~85% success, zero stamina ~50% success.
                    success_chance = 0.5 + 0.35 * tackler.stamina
                    if random.random() < success_chance:
                        self.last_tackle_t = self.t
                        tackler.stamina = _clamp(tackler.stamina - 0.08, 0.15, 1.0)
                        self.stats[tackler.team]["tackles"] += 1
                        events.append({"type": "TACKLE", "team": tackler.team,
                                       "player": tackler.id})
                        ball.owner = tackler.id
                        ball.last_touch = tackler.id
                        ball.vel = [0.0, 0.0]
                        # Brief protection so the new carrier cannot be tackled
                        # straight back on the following frame.
                        ball.shield_until = self.t + 0.6
                        # Slow down the player who just lost the ball:
                        # a tackle disrupts their momentum.
                        if carrier is not None and carrier.team != tackler.team:
                            # Reduce their speed by 60% for a brief moment
                            carrier.vel = [v * 0.4 for v in carrier.vel]
                    else:
                        # Tackle missed: player still expends some stamina for the
                        # effort, but possession stays with the carrier.
                        tackler.stamina = _clamp(tackler.stamina - 0.03, 0.15, 1.0)
            return
        # A keeper in their own six-yard box may smother a shot immediately.
        # The short post-kick shield only stops an outfield player from
        # regaining the ball at the kicker's feet; without this exception a
        # 30 m/s shot travels ~10 m before it can be claimed, so a keeper
        # standing right in front of the ball could never make a save.
        # Only an opponent's kick counts as a save: a keeper must not be able
        # to instantly re-claim its own GK_DISTRIBUTE pass during the shield.
        kicker = self.players.get(ball.last_touch)
        keeper_save = kicker is not None and any(
            p.role == "GK" and p.team != kicker.team
            and self._in_own_box(p)
            and math.dist(p.pos, ball.pos) <= 1.6
            for p in self.players.values()
        )
        if self.t < ball.shield_until and not keeper_save:
            return
        speed = math.hypot(ball.vel[0], ball.vel[1])
        candidates: list[tuple[float, Player]] = []
        for player in self.players.values():
            radius = 1.05
            if speed > 15.0:
                radius = 0.65
            if player.role == "GK" and self._in_own_box(player):
                radius = 1.6
            distance = math.dist(player.pos, ball.pos)
            if distance <= radius:
                bias = 0.25 if player.role == "GK" else 0.0
                candidates.append((distance - bias, player))
        if not candidates:
            return
        _, winner = min(candidates, key=lambda item: item[0])
        previous = ball.last_touch
        if previous and previous in self.players and self.players[previous].team != winner.team:
            # Tackle when ball is loose OR when tackle succeeds in taking possession
            tackle_condition = (
                # Ball was loose and tackle won possession
                speed < self.tackle_speed_threshold and math.dist(self.players[previous].pos, winner.pos) < self.tackle_distance_threshold
                # OR tackle while ball was owned (now changes possession)
                or (ball.owner is not None and winner.id != ball.owner and
                    math.dist(self.players[previous].pos, winner.pos) < self.tackle_distance_threshold)
            )
            if tackle_condition:
                self.stats[winner.team]["tackles"] += 1
                events.append({"type": "TACKLE", "team": winner.team,
                               "player": winner.id})
        ball.owner = winner.id
        ball.last_touch = winner.id
        ball.vel = [0.0, 0.0]

    def _in_own_box(self, player: Player) -> bool:
        direction = ATTACK_DIR[player.team]
        own_goal = -direction * HALF_LENGTH
        depth = direction * (player.pos[0] - own_goal)
        return 0 <= depth <= GOAL_BOX_LENGTH and abs(player.pos[1]) <= 9.16

    def _attach_ball(self) -> None:
        if self.ball.owner is None:
            return
        owner = self.players[self.ball.owner]
        x = math.cos(owner.facing) * 0.62
        y = math.sin(owner.facing) * 0.62
        self.ball.pos = [
            _clamp(owner.pos[0] + x, -X_LIMIT, X_LIMIT),
            _clamp(owner.pos[1] + y, -Y_LIMIT, Y_LIMIT),
        ]
        self.ball.vel = list(owner.vel)

    def _reset_kickoff(self, conceding: str) -> None:
        self.ball = Ball()
        self.freeze_until = self.t + 0.9
        self.phase = "kickoff"
        positions = self.start_positions()
        for pid, (x, y) in positions.items():
            self.players[pid].pos = [x, y]
            self.players[pid].vel = [0.0, 0.0]
        # Kick off to the conceding side.
        taker = min((p for p in self.players.values() if p.team == conceding),
                    key=lambda p: abs(p.pos[0]))
        self.ball.owner = taker.id
        self.ball.last_touch = taker.id

    def _restart(self, kind: str, team: str, coordinate: float) -> None:
        if kind == "THROW_IN":
            self.ball.pos = [_clamp(coordinate, -HALF_LENGTH + 1, HALF_LENGTH - 1),
                             _clamp(math.copysign(HALF_WIDTH - 0.5, coordinate or 1),
                                    -HALF_WIDTH + 0.5, HALF_WIDTH - 0.5)]
        else:
            direction = ATTACK_DIR[team]
            self.ball.pos = [direction * (HALF_LENGTH - 8.0), 0.0]
        self.ball.vel = [0.0, 0.0]
        self.ball.shield_until = self.t + 0.25
        candidates = [p for p in self.players.values() if p.team == team]
        if candidates:
            taker = min(candidates, key=lambda p: math.dist(p.pos, self.ball.pos))
            self.ball.owner = taker.id
            self.ball.last_touch = taker.id
        self.freeze_until = self.t + 0.35
        self.phase = kind.lower()
