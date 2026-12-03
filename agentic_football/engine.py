"""Match orchestration: 60 Hz physics, 2 s parallel decision ticks, hard budgets."""

from __future__ import annotations

import json
import queue
import random
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .commands import AgentCommand, Validation, validate_command
from .models import ModelTimeout, OllamaModel, apply_model_overrides
from .physics import Ball, World
from .rules import propose
from .state import AWAY, HOME
from .team import Team, parse_formation

Listener = Callable[[dict[str, Any]], None]


@dataclass
class MatchConfig:
    duration: float = 120.0
    # Local-friendly defaults; AWS workshop timing is 2s / 1s.
    tick_interval: float = 6.0
    decision_budget: float = 5.0
    fps: int = 60
    seed: int = 7
    real_time: bool = True
    frame_every: int = 3
    log_path: str | None = None
    debug_log: bool = False
    warm_models: bool = False
    stagger_away: float = 2.0  # spread local LLM load across the decision tick
    tackle_speed_threshold: float = 6.0  # ball speed above which no tackle stat
    tackle_distance_threshold: float = 4.0  # max distance (m) for tackle count


class Match:
    """Two teams, one pitch, ten autonomous agents."""

    def __init__(self, home: Team, away: Team, config: MatchConfig | None = None) -> None:
        self.config = config or MatchConfig()
        self.home = home.bind(HOME, debug_log=config.debug_log if config else False)
        self.away = away.bind(AWAY, debug_log=config.debug_log if config else False)
        self.teams = {HOME: self.home, AWAY: self.away}
        self.agents = {**self.home.agents, **self.away.agents}
        self.player_configs = {
            p.id: p for team in (self.home, self.away) for p in team.players
        }
        self.world = World([self.home, self.away], seed=self.config.seed,
                   tackle_speed_threshold=self.config.tackle_speed_threshold,
                   tackle_distance_threshold=self.config.tackle_distance_threshold)
        self.score = {HOME: 0, AWAY: 0}
        self.coach = {HOME: self.home.coach_message, AWAY: self.away.coach_message}
        self.tactics = {HOME: self.home.tactics, AWAY: self.away.tactics}
        self.commands = {pid: AgentCommand() for pid in self.agents}
        self.stats = {
            side: {"decisions": 0, "timeouts": 0, "errors": 0, "fast": 0,
                   "latencies": []}
            for side in (HOME, AWAY)
        }

        self.tick = 0
        self._sim_t = 0.0
        self._next_tick_at = 0.0
        self._steps = 0
        self.status = "idle"
        self.speed = 1.0

        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=10, thread_name_prefix="agent")
        self._pending: dict[str, tuple[Future, float]] = {}
        self._thread: threading.Thread | None = None
        self._listeners: list[Listener] = []
        self.events: list[dict[str, Any]] = []
        self.frames: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=64)
        self.latest_frame: dict[str, Any] | None = None
        self._log_file = None
        if self.config.log_path:
            path = Path(self.config.log_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = path.open("w", encoding="utf-8")
        if self.config.warm_models:
            self._warm_models()

    # -------- lifecycle --------------------------------------------------

    def _warm_models(self) -> None:
        seen: set[str] = set()
        for agent in self.agents.values():
            model = agent.model
            if isinstance(model, OllamaModel) and model.model not in seen:
                seen.add(model.model)
                model.warm()

    def start(self) -> "Match":
        with self._lock:
            if self.status in ("idle", "finished"):
                self.reset()
            self.status = "running"
            self.record_event("START", text="Kick-off!", budget=self.config.decision_budget)
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="match-loop")
        self._thread.start()
        return self

    def pause(self) -> None:
        with self._lock:
            if self.status == "running":
                self.status = "paused"
                self.record_event("PAUSE", text="Match paused")
                self._publish_frame()

    def resume(self) -> None:
        with self._lock:
            if self.status == "paused":
                self.status = "running"
                self.record_event("RESUME", text="Match resumed")

    def reset(self) -> None:
        with self._lock:
            for future, _ in self._pending.values():
                future.cancel()
            self._pending.clear()
            self.world.reset()
            self.score = {HOME: 0, AWAY: 0}
            self.role_board = {pid: agent.role for pid, agent in self.agents.items()}
            self.commands = {pid: AgentCommand() for pid in self.agents}
            for stats in self.stats.values():
                stats["decisions"] = 0
                stats["timeouts"] = 0
                stats["errors"] = 0
                stats["fast"] = 0
                stats["latencies"].clear()
            self.events.clear()
            self.tick = 0
            self._sim_t = 0.0
            self._next_tick_at = 0.0
            self._steps = 0
            self.status = "idle"
            self._publish_frame()

    def stop(self) -> None:
        with self._lock:
            self.status = "idle"
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def close(self) -> None:
        self.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._log_file:
            self._log_file.close()
            self._log_file = None

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        step_time = 1.0 / max(1, self.config.fps)
        while True:
            with self._lock:
                if self.status != "running":
                    break
            began = time.perf_counter()
            self.step()
            if not self.config.real_time:
                continue
            remaining = step_time / max(0.05, self.speed) - (time.perf_counter() - began)
            if remaining > 0:
                time.sleep(remaining)
            if self.status == "paused":
                time.sleep(0.02)

    def step(self, dt: float | None = None) -> None:
        """Advance exactly one physics frame (thread-safe)."""
        dt = dt or 1.0 / max(1, self.config.fps)
        with self._lock:
            if self.status != "running":
                return
            now = self._sim_t
            if now >= self._next_tick_at and now < self.config.duration:
                self.tick += 1
                self._next_tick_at = now + self.config.tick_interval
                self._dispatch_tick(now)
            self._collect_pending()

            for event in self.world.step(dt, self.commands, now):
                kind = event.pop("type")
                if "kind" in event:  # RESTART events carry a restart kind
                    event["restart_kind"] = event.pop("kind")
                if kind == "GOAL":
                    self.score[event["team"]] += 1
                self.record_event(kind, **event)
            self._sim_t = now + dt
            self._steps += 1

            if self._steps % max(1, int(0.1 / dt)) == 0:
                self._write_log({"kind": "frame", "t": round(self._sim_t, 3),
                                 "frame": self.snapshot()})
            if self._steps % max(1, self.config.frame_every) == 0:
                self._publish_frame()
            if self._sim_t >= self.config.duration:
                self._finish()

    def _finish(self) -> None:
        # Give in-flight decisions a last chance to land before the whistle.
        wait_for = min(0.5, max(0.0, self.config.decision_budget))
        for future, _ in list(self._pending.values()):
            try:
                future.result(timeout=wait_for)
            except Exception:
                pass
        self._collect_pending()
        self.status = "finished"
        for future, _ in self._pending.values():
            future.cancel()
        self._pending.clear()
        self.record_event("FINAL", text="FULL TIME — final whistle")
        self._publish_frame()

    # -------- inference -------------------------------------------------

    def _drain_previous_tick(self) -> None:
        """Never let a new decision point overwrite an in-flight decision."""
        if not self._pending:
            return
        grace = min(0.1, max(0.0, self.config.decision_budget))
        for future, _ in list(self._pending.values()):
            if not future.done():
                try:
                    future.result(timeout=grace)
                except Exception:
                    pass
        self._collect_pending()
        for pid in list(self._pending):
            self._mark_timeout(pid)
        self._pending.clear()

    def _dispatch_tick(self, now: float) -> None:
        self._drain_previous_tick()
        stats: dict[str, Any] = {}
        for side in (HOME, AWAY):
            engine_stats, world_stats = self.stats[side], self.world.stats[side]
            stats[side] = {
                "shots": world_stats["shots"],
                "passes": world_stats["passes"],
                "possession": round(world_stats["possession"], 1),
                "decisions": engine_stats["decisions"],
                "timeouts": engine_stats["timeouts"],
            }
        snapshot = self.world.to_state(
            t=now, duration=self.config.duration, tick=self.tick,
            score=self.score, coach=self.coach,
            tactics=self.tactics, stats=stats,
        )
        # Submit all agents in randomized order to spread LLM load across
        # both teams rather than batching home then away (or always home first).
        all_pids = list(self.home.agents.keys()) + list(self.away.agents.keys())
        random.shuffle(all_pids)
        for pid in all_pids:
            future = self._executor.submit(self._think, pid, snapshot)
            self._pending[pid] = (future, time.perf_counter())
        self.record_event("TICK", text=f"Decision point #{self.tick}",
                          tick=self.tick, count=len(self.agents))

    def _think(self, pid: str, snapshot: Any) -> tuple[AgentCommand, Validation,
                                                      float, str, str, float]:
        began = time.perf_counter()
        player_config = self.player_configs[pid]
        agent = self.agents[pid]
        agent.set_tick(snapshot.tick)
        if player_config.fast_rules:
            proposal = propose(snapshot.view_for(pid))
            threshold = (player_config.fast_threshold
                         if player_config.fast_threshold is not None
                         else self.teams[self.world.players[pid].team].fast_threshold)
            if proposal.confidence >= threshold:
                validation = validate_command(proposal.command, snapshot, pid)
                return (validation.command, validation, 0.0, "fast", "",
                        proposal.confidence)
        error = ""
        try:
            command = agent.structured_output(AgentCommand, snapshot)
        except ModelTimeout as exc:
            # Keep playing if the fast rule can cover a slow model's decision.
            fallback = propose(snapshot.view_for(pid))
            validation = validate_command(fallback.command, snapshot, pid)
            return (validation.command, validation,
                    time.perf_counter() - began, "fast-fallback", str(exc),
                    fallback.confidence)
            error = f"{type(exc).__name__}: {exc}"[:160]
            command = AgentCommand(type="IDLE", rationale="model error")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:160]
            command = AgentCommand(type="IDLE", rationale="model error")
        validation = validate_command(command, snapshot, pid)
        return (validation.command, validation,
                time.perf_counter() - began, "llm", error, 0.0)

    def _collect_pending(self) -> None:
        now = time.perf_counter()
        budget = self.config.decision_budget + 0.08  # scheduling slack
        for pid, (future, submitted) in list(self._pending.items()):
            elapsed = now - submitted
            if not future.done() and elapsed <= budget:
                continue
            self._pending.pop(pid, None)
            if elapsed > budget:
                self._mark_timeout(pid)
                future.cancel()
                continue
            try:
                command, validation, latency, source, error, confidence = future.result()
            except Exception as exc:
                command = AgentCommand(type="IDLE", rationale="worker error")
                validation, latency, source, confidence = (Validation(command),
                                                           0.0, "error", 0.0)
                error = str(exc)[:160]
            self._apply(pid, command, validation, latency, source, error, confidence)

    def _apply(self, pid: str, command: AgentCommand, validation: Validation,
               latency: float, source: str, error: str,
               confidence: float = 0.0) -> None:
        player = self.world.players[pid]
        player.command = command.type.value
        player.rationale = command.rationale
        player.last_latency = latency
        player.timed_out = False
        self.commands[pid] = command
        stats = self.stats[player.team]
        stats["decisions"] += 1
        stats["latencies"].append(latency)
        if source == "fast":
            stats["fast"] += 1
        if error:
            stats["errors"] += 1
            self.record_event("MODEL_ERROR", player=pid, text=f"{pid}: {error}",
                              command=command.type.value)
        if validation.adjusted:
            self.record_event("VALIDATION", player=pid,
                              text=f"{pid}: {validation.reason}",
                              command=command.type.value)
        self._write_log({
            "kind": "decision", "t": round(self._sim_t, 3), "tick": self.tick,
            "player": pid, "source": source, "latency": round(latency, 3),
            "confidence": round(confidence, 3),
            "command": command.model_dump(mode="json"),
            "validation": validation.reason, "error": error,
        })

    def _mark_timeout(self, pid: str) -> None:
        player = self.world.players[pid]
        player.command = "IDLE"
        player.rationale = "latency budget missed"
        player.timed_out = True
        player.last_latency = self.config.decision_budget
        self.commands[pid] = AgentCommand(type="IDLE", rationale="timeout")
        self.stats[player.team]["timeouts"] += 1
        self.record_event("TIMEOUT", player=pid,
                          text=f"{pid} missed the {self.config.decision_budget:g}s budget — IDLE")

    # -------- observability ---------------------------------------------

    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def set_coach(self, team: str, message: str) -> None:
        if team not in (HOME, AWAY):
            raise ValueError("team must be 'home' or 'away'")
        message = " ".join(str(message).split())[:240]
        with self._lock:
            self.coach[team] = message
            self.record_event("COACH", team=team, text=f"Coach ({team}): {message}")
            self._publish_frame()

    def configure(self, *, budget: float | None = None,
                  tick: float | None = None,
                  stagger: float | None = None,
                  speed: float | None = None,
                  timeout: float | None = None,
                  temperature: float | None = None,
                  top_p: float | None = None,
                  num_predict: int | None = None,
                  seed: int | None = None,
                  num_ctx: int | None = None,
                  think: bool | None = None,
                  keep_alive: str | None = None,
                  warm_timeout: float | None = None,
                  memory: int | None = None,
                  memory_enabled: bool | None = None,
                  fast_rules: bool | None = None,
                  fast_threshold: float | None = None) -> dict[str, Any]:
        """Change budgets, model settings, memory and tactics at runtime.

        Knobs left as ``None`` are unchanged. Changing ``budget`` also updates
        model timeouts unless an explicit ``timeout`` is supplied.
        """
        changes = {
            "timeout": timeout, "temperature": temperature, "top_p": top_p,
            "num_predict": num_predict, "seed": seed, "num_ctx": num_ctx,
            "think": think, "keep_alive": keep_alive,
            "warm_timeout": warm_timeout,
        }
        if budget is not None:
            if budget <= 0:
                raise ValueError("budget must be greater than zero")
            self.config.decision_budget = float(budget)
            if timeout is None:
                changes["timeout"] = float(budget)
        with self._lock:
            if tick is not None:
                if tick <= 0:
                    raise ValueError("tick must be greater than zero")
                self.config.tick_interval = float(tick)
            if stagger is not None:
                self.config.stagger_away = max(0.0, float(stagger))
            if speed is not None:
                self.speed = max(0.05, min(8.0, float(speed)))
            for agent in self.agents.values():
                apply_model_overrides(agent.model, **changes)
                if memory is not None or memory_enabled is not None:
                    agent.memory.configure(max_items=memory,
                                           enabled=memory_enabled)
            if fast_rules is not None:
                for player in self.player_configs.values():
                    player.fast_rules = bool(fast_rules)
            if fast_threshold is not None:
                if not 0.0 <= fast_threshold <= 1.0:
                    raise ValueError("fast_threshold must be between 0 and 1")
                for player in self.player_configs.values():
                    player.fast_threshold = float(fast_threshold)
            self.record_event("CONFIG", text="Runtime configuration updated",
                              budget=self.config.decision_budget,
                              tick=self.config.tick_interval)
            self._publish_frame()
        return self.current_config()

    def set_tactics(self, team: str, tactics: str) -> None:
        """Change a team's tactics mid-match; agents see it on the next tick."""
        if team not in (HOME, AWAY):
            raise ValueError("team must be 'home' or 'away'")
        tactics = " ".join(str(tactics).split())[:240]
        with self._lock:
            self.tactics[team] = tactics
            self.teams[team].tactics = tactics
            for agent in self.teams[team].agents.values():
                agent.set_tactics(tactics)
            self.record_event("TACTICS", team=team,
                              text=f"{self.teams[team].name}: {tactics or 'default tactics'}")
            self._publish_frame()

    def set_formation(self, team: str, formation: str) -> None:
        """Switch a team's 5-a-side formation (e.g. '1-1-2')."""
        if team not in (HOME, AWAY):
            raise ValueError("team must be 'home' or 'away'")
        parse_formation(formation)  # validate before mutating anything
        with self._lock:
            self.teams[team].formation = formation
            self.world.formations[team] = formation
            if self.status in ("idle", "finished"):
                self.world.ball = Ball()
                for pid, (x, y) in self.world.start_positions().items():
                    self.world.players[pid].pos = [x, y]
                    self.world.players[pid].vel = [0.0, 0.0]
            self.record_event("FORMATION", team=team, formation=formation,
                              text=f"{self.teams[team].name} switches to {formation}")
            self._publish_frame()

    def current_config(self, *, detailed: bool = False) -> dict[str, Any]:
        """Effective settings. ``detailed`` includes every agent and model."""
        models = [a.model for a in self.agents.values()]
        ollama = [m for m in models if isinstance(m, OllamaModel)]
        memories = [a.memory for a in self.agents.values()]
        config: dict[str, Any] = {
            "duration": self.config.duration,
            "tick": self.config.tick_interval,
            "budget": self.config.decision_budget,
            "stagger": self.config.stagger_away,
            "speed": self.speed,
            "fps": self.config.fps,
            "seed": self.config.seed,
            "timeout": ollama[0].timeout if ollama else None,
            "temperature": ollama[0].options.get("temperature") if ollama else None,
            "num_predict": ollama[0].options.get("num_predict") if ollama else None,
            "memory": memories[0].max_items if memories else 0,
            "memory_enabled": bool(memories and memories[0].enabled
                                   and memories[0].max_items > 0),
            "fast_players": sum(1 for p in self.player_configs.values()
                                if p.fast_rules),
            "fast_threshold": self.teams[HOME].fast_threshold,
            "formations": {side: self.teams[side].formation
                           for side in (HOME, AWAY)},
            "models": sorted({m.name for m in models}),
        }
        if detailed:
            config["agents"] = {pid: agent.config()
                                for pid, agent in self.agents.items()}
        return config

    def record_event(self, kind: str, **data: Any) -> dict[str, Any]:
        event = {
            "kind": "event", "t": round(self._sim_t, 2), "tick": self.tick,
            "type": kind, "text": data.pop("text", self._describe(kind, data)),
            **data,
        }
        with self._lock:
            self.events.append(event)
            del self.events[:-80]
            self._write_log(event)
            for listener in list(self._listeners):
                try:
                    listener(event)
                except Exception:
                    pass
        return event

    def _describe(self, kind: str, data: dict[str, Any]) -> str:
        name = self.teams.get(data.get("team", ""), None)
        team_name = name.name if name else data.get("team", "")
        if kind == "GOAL":
            scorer = data.get("scorer", "")
            return f"GOAL! {team_name}" + (f" — {scorer}" if scorer else "")
        if kind == "SHOT":
            return f"{data.get('player', '')} shoots towards {data.get('x')}, {data.get('y')}"
        if kind == "PASS":
            return f"{data.get('player', '')} passes to {data.get('target', '')}"
        if kind == "TACKLE":
            return f"{data.get('player', '')} wins the ball"
        if kind == "RESTART":
            return f"Restart: {data.get('kind', '').replace('_', ' ').lower()} ({team_name})"
        if kind == "CLEAR":
            return f"{data.get('player', '')} clears the danger"
        return kind.replace("_", " ").title()

    def _write_log(self, record: dict[str, Any]) -> None:
        if self._log_file:
            self._log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._log_file.flush()

    def _publish_frame(self) -> None:
        self.latest_frame = self.snapshot()
        try:
            self.frames.put_nowait(self.latest_frame)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put_nowait(self.latest_frame)

    def snapshot(self) -> dict[str, Any]:
        """The broadcast payload consumed by the web dashboard."""
        world = self.world
        stats = {}
        for side in (HOME, AWAY):
            engine_stats = self.stats[side]
            latencies = engine_stats["latencies"]
            world_stats = world.stats[side]
            stats[side] = {
                "shots": world_stats["shots"],
                "passes": world_stats["passes"],
                "tackles": world_stats["tackles"],
                "decisions": engine_stats["decisions"],
                "timeouts": engine_stats["timeouts"],
                "errors": engine_stats["errors"],
                "avgLatency": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
                "possession": 0.0,
            }
        possessed = sum(world.stats[s]["possession"] for s in (HOME, AWAY))
        for side in (HOME, AWAY):
            if possessed > 0:
                stats[side]["possession"] = round(
                    world.stats[side]["possession"] / possessed, 3)
            stats[side]["staminaAvg"] = world.stats[side].get("staminaAvg", 0.0)

        return {
            "type": "snapshot",
            "t": round(self._sim_t, 2),
            "duration": self.config.duration,
            "tick": self.tick,
            "status": self.status,
            "home": self.home.meta(self.score[HOME]),
            "away": self.away.meta(self.score[AWAY]),
            "ball": {
                "x": round(world.ball.pos[0], 2), "y": round(world.ball.pos[1], 2),
                "vx": round(world.ball.vel[0], 2), "vy": round(world.ball.vel[1], 2),
                "owner": world.ball.owner,
            },
            "players": [{
                "id": p.id, "team": p.team, "number": p.number, "role": p.role,
                "x": round(p.pos[0], 2), "y": round(p.pos[1], 2),
                "vx": round(p.vel[0], 2), "vy": round(p.vel[1], 2),
                "stamina": round(p.stamina, 3), "hasBall": p.has_ball,
                "command": p.command, "rationale": p.rationale,
                "lastLatency": round(p.last_latency, 3), "timedOut": p.timed_out,
            } for p in world.players.values()],
            "coach": dict(self.coach),
            "stats": stats,
            "events": self.events[-8:],
            "models": {**self.home.models(), **self.away.models()},
            "config": self.current_config(),
        }
