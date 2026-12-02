"""Command line entry points: play, models, replay."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .commands import AgentCommand
from .engine import Match, MatchConfig
from .models import CallableModel, ModelTimeout, OllamaModel
from .rules import fast_decide
from .server import create_app, create_replay_app
from .state import AWAY, HOME
from .team import PlayerConfig, Team


def _default_teams() -> tuple[Team, Team]:
    home = Team(
        name="Crimson Rovers", color="#ef476f", short="CR", side=HOME,
        tactics="press high, play quick one-touch passes, shoot early",
    )
    away = Team(
        name="Blue Bandits", color="#4cc9f0", short="BB", side=AWAY,
        tactics="stay compact, counter attack down the wings",
    )
    # Deterministic play for routine situations; the LLM decides the rest.
    for team in (home, away):
        for player in team.players:
            player.fast_rules = player.role in ("GK", "DEF", "MID")
    return home, away


def _apply_overrides(home: Team, away: Team, args: argparse.Namespace) -> None:
    if args.model:
        for team in (home, away):
            team.model = OllamaModel(args.model, timeout=args.budget)
            for player in team.players:
                player.model = team.model
    else:
        # CLI budget wins over per-agent defaults so the hard contract is clear.
        for team in (home, away):
            for model in [team.model] + [p.model for p in team.players]:
                if isinstance(model, OllamaModel):
                    model.timeout = args.budget
    if args.scripted:
        for team in (home, away):
            for player in team.players:
                player.model = CallableModel(
                    lambda view: fast_decide(view) or AgentCommand(
                        type="IDLE", rationale="no fast decision"
                    ),
                    name="python-rules",
                )


def _summary(match: Match) -> None:
    print("\n===== FULL TIME =====")
    print(f"{match.home.name} {match.score[HOME]} - {match.score[AWAY]} {match.away.name}")
    for side in (HOME, AWAY):
        stats = match.stats[side]
        latencies = stats["latencies"]
        average = sum(latencies) / len(latencies) if latencies else 0.0
        print(f"  {match.teams[side].name}: {stats['decisions']} decisions, "
              f"{stats['timeouts']} timeouts, {stats['errors']} errors, "
              f"avg {average * 1000:.0f} ms, {stats['fast']} fast-rule decisions")
    if match.config.log_path:
        print(f"  event log: {match.config.log_path}")


def _play(args: argparse.Namespace) -> int:
    home = Team.from_file(args.home) if args.home else _default_teams()[0]
    away = Team.from_file(args.away) if args.away else _default_teams()[1]
    _apply_overrides(home, away, args)
    config = MatchConfig(
        duration=args.duration, tick_interval=args.tick,
        decision_budget=args.budget, fps=args.fps, seed=args.seed,
        real_time=not args.no_real_time, log_path=args.log,
        warm_models=args.warm, stagger_away=args.stagger,
    )
    match = Match(home, away, config)
    match.speed = max(0.05, args.speed)
    print(f"Models: {match.home.models()} | {match.away.models()}")
    print(f"Match: {home.name} vs {away.name}, {args.duration}s, "
          f"{args.tick}s ticks, {args.budget}s budget")
    if args.ui:
        import uvicorn

        app = create_app(match)
        print(f"Open http://{args.host}:{args.port} — press START in the dashboard")
        match.start()
        try:
            uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        finally:
            match.close()
            _summary(match)
        return 0

    def printer(event: dict[str, Any]) -> None:
        if event["type"] in {"GOAL", "TIMEOUT", "MODEL_ERROR", "VALIDATION",
                             "FINAL", "START", "COACH"}:
            print(f"[{event['t']:6.1f}s] {event['text']}")

    match.add_listener(printer)
    match.start()
    try:
        match.wait()
    except KeyboardInterrupt:
        match.stop()
    finally:
        _summary(match)
        match.close()
    return 0


def _models(args: argparse.Namespace) -> int:
    try:
        available = OllamaModel.list_available(args.host)
    except Exception as exc:
        print(f"Cannot reach Ollama at {args.host}: {exc}")
        return 1
    if not available:
        print("No models installed. Try: ollama pull lfm3:latest")
        return 1
    print(f"Models at {args.host}:")
    for item in sorted(available, key=lambda m: m["size"]):
        size = item["size"] / 1e9
        print(f"  {item['name']:<32} {size:5.2f} GB  {item['params']}")
    recommended = OllamaModel.choose(host=args.host)
    print(f"\nRecommended for the 1s decision budget: {recommended.model}")
    print("Choose per agent: Agent(model=OllamaModel('name'), system_prompt='...')")
    return 0


def _replay(args: argparse.Namespace) -> int:
    import uvicorn

    app = create_replay_app(args.log, speed=args.speed)
    print(f"Replay at http://{args.host}:{args.port} ({args.log})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-football",
        description="Ollama-backed multi-agent football with live visualisation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    play = sub.add_parser("play", help="run a match")
    play.add_argument("--home", help="Python file defining a Team")
    play.add_argument("--away", help="Python file defining a Team")
    play.add_argument("--duration", type=float, default=120.0)
    play.add_argument("--tick", type=float, default=6.0,
                      help="seconds between decision points (AWS workshop: 2)")
    play.add_argument("--budget", type=float, default=5.0,
                      help="hard per-agent decision budget (AWS workshop: 1)")
    play.add_argument("--fps", type=int, default=60)
    play.add_argument("--seed", type=int, default=7)
    play.add_argument("--model", help="override the model for every agent")
    play.add_argument("--scripted", action="store_true",
                      help="use Python rules instead of an LLM (no Ollama needed)")
    play.add_argument("--ui", action="store_true", help="launch the live dashboard")
    play.add_argument("--host", default="127.0.0.1")
    play.add_argument("--port", type=int, default=8000)
    play.add_argument("--log", help="write an NDJSON event/frame log")
    play.add_argument("--speed", type=float, default=1.0)
    play.add_argument("--warm", action="store_true", help="preload models before kickoff")
    play.add_argument("--stagger", type=float, default=2.0,
                      help="delay away-team inference to spread local Ollama load")
    play.add_argument("--no-real-time", action="store_true",
                      help="run physics as fast as possible (tests/demos)")
    play.set_defaults(func=_play)

    models = sub.add_parser("models", help="list installed Ollama models")
    models.add_argument("--host", default="http://localhost:11434")
    models.set_defaults(func=_models)

    replay = sub.add_parser("replay", help="replay a recorded NDJSON match")
    replay.add_argument("log")
    replay.add_argument("--host", default="127.0.0.1")
    replay.add_argument("--port", type=int, default=8000)
    replay.add_argument("--speed", type=float, default=1.0)
    replay.set_defaults(func=_replay)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
