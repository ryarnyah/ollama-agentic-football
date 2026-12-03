"""Command line entry points: play, models, replay."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .agent import AgentMemory
from .commands import AgentCommand
from .config import (
    agent_kwargs_from_mapping,
    load_config,
    match_config_from_mapping,
    merge_layers,
    model_kwargs_from_mapping,
    settings_from_args,
)
from .engine import Match, MatchConfig
from .models import CallableModel, OllamaModel, apply_model_overrides
from .rules import fast_decide
from .server import create_app, create_replay_app
from .state import AWAY, HOME
from .team import Team, parse_formation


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


def _resolve_settings(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Layer file settings under explicitly supplied CLI flags."""
    file_config = load_config(args.config) if args.config else {}
    settings = merge_layers(file_config, settings_from_args(args))
    settings["model"] = model_kwargs_from_mapping(settings["model"])
    settings["agent"] = agent_kwargs_from_mapping(settings["agent"])

    match_config = match_config_from_mapping(settings["match"])
    # Pass debug_log from CLI --debug-log flag
    if args.debug_log is not None:
        match_config.debug_log = args.debug_log
    budget = match_config.decision_budget
    # Budget is the hard deadline; unless a separate timeout was requested,
    # model HTTP timeouts follow it.
    settings["model"].setdefault("timeout", budget)
    settings["match"]["_match_config"] = match_config
    settings["paths"] = {
        "home": args.home or file_config.get("home"),
        "away": args.away or file_config.get("away"),
        "formation_home": getattr(args, "formation_home", None) or file_config.get("formation_home"),
        "formation_away": getattr(args, "formation_away", None) or file_config.get("formation_away"),
    }
    return settings


def _apply_overrides(home: Team, away: Team, settings: dict[str, Any]) -> None:
    model_settings = dict(settings.get("model", {}))
    agent_settings = settings.get("agent", {})
    paths = settings.get("paths", {})

    for team, key in ((home, "formation_home"), (away, "formation_away")):
        formation = paths.get(key)
        if formation:
            parse_formation(str(formation))
            team.formation = str(formation)
            # Auto-generated squads follow the new role distribution.
            if all(not p.system_prompt and p.model is None for p in team.players):
                team.players = team._default_players()

    if model_settings.get("name"):
        kwargs = {k: v for k, v in model_settings.items() if k != "name"}

        def new_model() -> OllamaModel:
            return OllamaModel(model_settings["name"], **kwargs)

        for team in (home, away):
            team.model = new_model()
            for player in team.players:
                player.model = team.model
    else:
        changes = {k: v for k, v in model_settings.items() if k != "host"}
        for team in (home, away):
            for model in [team.model] + [p.model for p in team.players]:
                if isinstance(model, OllamaModel):
                    if "host" in model_settings:
                        model.host = str(model_settings["host"]).rstrip("/")
                    apply_model_overrides(model, **changes)

    for team in (home, away):
        for player in team.players:
            if "memory" in agent_settings:
                size = max(0, int(agent_settings["memory"]))
                player.memory = AgentMemory(max_items=size, enabled=size > 0)
            if "fast_rules" in agent_settings:
                player.fast_rules = bool(agent_settings["fast_rules"])
            if "fast_threshold" in agent_settings:
                player.fast_threshold = float(agent_settings["fast_threshold"])


def _scripted_teams(home: Team, away: Team) -> None:
    for team in (home, away):
        for player in team.players:
            player.model = CallableModel(
                lambda view: fast_decide(view) or AgentCommand(
                    type="IDLE", rationale="no fast decision"
                ),
                name="python-rules",
            )


def _summary(match: Match) -> None:
    config = match.current_config()
    print("\n===== FULL TIME =====")
    print(f"{match.home.name} {match.score[HOME]} - {match.score[AWAY]} {match.away.name}")
    print(f"  Config: budget={config['budget']}s tick={config['tick']}s "
          f"timeout={config['timeout']}s temperature={config['temperature']} "
          f"memory={config['memory']} fast_players={config['fast_players']}")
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
    settings = _resolve_settings(args)
    home_path = settings["paths"]["home"]
    away_path = settings["paths"]["away"]
    home = Team.from_file(home_path) if home_path else _default_teams()[0]
    away = Team.from_file(away_path) if away_path else _default_teams()[1]
    _apply_overrides(home, away, settings)
    if args.scripted:
        _scripted_teams(home, away)

    config: MatchConfig = settings["match"]["_match_config"]
    match = Match(home, away, config)
    match.speed = float(settings["match"].get("speed", 1.0))
    print(f"Models: {match.home.models()} | {match.away.models()}")
    print(f"Match: {home.name} vs {away.name}, {config.duration}s, "
          f"{config.tick_interval}s ticks, {config.decision_budget}s budget, "
          f"timeout={match.current_config()['timeout']}s, "
          f"temperature={match.current_config()['temperature']}, "
          f"memory={match.current_config()['memory']}")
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
                             "FINAL", "START", "COACH", "CONFIG"}:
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
    print(f"\nRecommended local model: {recommended.model}")
    print("Choose per agent: Agent(model=OllamaModel('name', timeout=...), ...)")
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
    play.add_argument("--config", help="JSON/TOML config file (lowest CLI precedence)")
    play.add_argument("--home", help="Python file defining a Team")
    play.add_argument("--away", help="Python file defining a Team")
    play.add_argument("--formation-home", default=None,
                      help="home formation, e.g. 1-1-2, 2-1-1, 1-2-1")
    play.add_argument("--formation-away", default=None,
                      help="away formation, e.g. 1-1-2, 2-1-1, 1-2-1")
    play.add_argument("--duration", type=float, default=None,
                      help="match length in seconds (default: 120)")
    play.add_argument("--tick", type=float, default=None,
                      help="seconds between decision points (AWS: 2)")
    play.add_argument("--budget", type=float, default=None,
                      help="hard per-agent decision budget (AWS: 1)")
    play.add_argument("--timeout", type=float, default=None,
                      help="model request timeout; defaults to --budget")
    play.add_argument("--temperature", type=float, default=None)
    play.add_argument("--top-p", type=float, default=None)
    play.add_argument("--num-predict", type=int, default=None)
    play.add_argument("--model-seed", type=int, default=None)
    play.add_argument("--num-ctx", type=int, default=None)
    play.add_argument("--think", action=argparse.BooleanOptionalAction,
                      default=None, help="enable/disable model thinking")
    play.add_argument("--keep-alive", default=None)
    play.add_argument("--warm-timeout", type=float, default=None)
    play.add_argument("--ollama-host", default=None)
    play.add_argument("--memory", type=int, default=None,
                      help="memory notes per agent; 0 disables memory")
    play.add_argument("--fast-threshold", type=float, default=None,
                      help="minimum rule confidence to skip the LLM (0..1)")
    rules = play.add_mutually_exclusive_group()
    rules.add_argument("--fast-rules", dest="fast_rules",
                       action="store_true", default=None,
                       help="force deterministic fast decisions for all players")
    rules.add_argument("--no-fast-rules", dest="fast_rules",
                       action="store_false",
                       help="force every decision through the model")
    play.add_argument("--fps", type=int, default=None)
    play.add_argument("--seed", type=int, default=None, help="physics seed")
    play.add_argument("--model", help="override the model name for every agent")
    play.add_argument("--scripted", action="store_true",
                      help="use Python rules instead of an LLM (no Ollama needed)")
    play.add_argument("--ui", action="store_true", help="launch the live dashboard")
    play.add_argument("--host", default="127.0.0.1", help="dashboard bind address")
    play.add_argument("--port", type=int, default=8000)
    play.add_argument("--log", help="write an NDJSON event/frame log")
    play.add_argument("--debug-log", action="store_true", default=None,
                      help="enable per-player prompt/response debug logging")
    play.add_argument("--speed", type=float, default=None)
    play.add_argument("--warm", action="store_true", default=None,
                      help="preload models before kickoff")
    play.add_argument("--stagger", type=float, default=None,
                      help="delay away-team inference to spread Ollama load")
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
