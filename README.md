# Ollama Agentic Football

A local, Ollama-backed version of the **AWS Agentic Football Cup**: five autonomous
agents per side play a live 5-a-side match, with structured decisions, hard latency
budgets, physics, emergent coordination, a replay log and a broadcast-style web
visualisation.

No AWS account, Bedrock keys or cloud inference required — the model is chosen
through the Python API, just like `BedrockModel(model_id=...)` on AWS:

```python
from agentic_football import Agent, OllamaModel, AgentCommand

striker = Agent(
    model=OllamaModel("lfm3:latest", timeout=1.0),
    system_prompt="You press high. Shoot when the lane opens.",
)
command = striker.structured_output(AgentCommand, game_state)
```

## How it maps to AWS Agentic Football

| AWS workshop | Here |
| --- | --- |
| 5 Strands agents per team, 5v5 | 5 `Agent` objects per `Team` |
| `BedrockModel(model_id=...)` | `OllamaModel("lfm3:latest", ...)` (or `CallableModel`) |
| Structured output via Pydantic | `AgentCommand` + flat JSON-schema constrained decoding |
| 2 s decision tick, 1 s hard budget | `MatchConfig(tick_interval=..., decision_budget=...)`; late players IDLE |
| Parallel invocation of 10 agents | `ThreadPoolExecutor`, physics never blocks on inference |
| Human coach free-text channel | `match.set_coach("home", "press higher")` / dashboard inputs |
| No orchestrator, emergent roles | every agent reads the same state and decides for itself |
| Rule / LLM hybrid decision pipeline | `fast_decide()` fast path + LLM + semantic validation |
| NDJSON event log in S3 | `--log match.ndjson` + `agentic-football replay` |
| Memory / Gateway / Observability | `AgentMemory`, `tools=[callable]`, per-decision event log |

## Quickstart

```bash
pip install -e .
ollama pull lfm3:latest          # a small local model that fits the budget
agentic-football models          # see what is installed / get a recommendation
python -c "import agentic_football as af; print(af.list_models())"  # same via API
agentic-football play --ui       # http://127.0.0.1:8000
```

Press **START** in the dashboard. The default squads use deterministic fast
rules for routine situations and Ollama for tactical decisions. Local Ollama
typically needs 1–2 s per command and serves requests serially, so the CLI
defaults to a **6 s tick / 5 s budget with a 2 s stagger for the away team**.
To reproduce the AWS workshop timing on faster hardware use
`--tick 2 --budget 1 --stagger 0`.

Run two prompt-tuned example teams:

```bash
agentic-football play \
  --home examples/crimson_rovers.py \
  --away examples/blue_bandits.py \
  --ui --duration 120 --warm \
  --log matches/cup-final.ndjson
```

No GPU / Ollama? Run the fully scripted controller (instant, deterministic):

```bash
agentic-football play --scripted --duration 120 --ui
```

Replay a recorded match in the browser:

```bash
agentic-football replay matches/cup-final.ndjson --port 8000
```

## Program your players

### Choose a model per agent

```python
from agentic_football import OllamaModel, PlayerConfig, Team

fast = OllamaModel("lfm3:latest", options={"temperature": 0, "num_predict": 64},
                   timeout=3.0)
bigger = OllamaModel("qwen2.5:7b", timeout=5.0)

team = Team(
    name="Crimson Rovers", color="#ef476f", side="home",
    tactics="press high, play quick one-touch passes",
    model=fast,                                   # squad default
    players=[
        PlayerConfig(role="GK", fast_rules=True),  # deterministic keeper
        PlayerConfig(role="DEF", fast_rules=True),
        PlayerConfig(role="DEF", system_prompt="Mark the closest forward."),
        PlayerConfig(role="MID", model=bigger,     # this role gets a bigger model
                     system_prompt="Find the penetrating pass."),
        PlayerConfig(role="STR", fast_rules=True),
    ],
)
```

Save that as `my_team.py` and pass it with `--home my_team.py`. The file must
define a `team` variable or a `build_team()` function. Models can also be
swapped at runtime:

```python
agent.set_model(OllamaModel("lfm3:latest", timeout=1.0))
```

### Command schema

Every tick the server hands each agent a compact view of the world (rounded
coordinates, teammates, opponents, ball velocity, score, clock, coach message,
and a plain-English `situation`). The model must return exactly one command:

```json
{
  "type": "PASS",
  "target_player_id": "H3",
  "target": [12.5, 4.0],
  "power": 0.8,
  "rationale": "find the runner"
}
```

Commands: `MOVE_TO`, `PASS`, `SHOOT`, `DRIBBLE`, `PRESS_BALL`, `MARK`,
`INTERCEPT`, `TACKLE`, `CLEAR`, `IDLE`, `GK_DISTRIBUTE`.

### Three-layer decision pipeline

1. **Fast layer** — `PlayerConfig(fast_rules=True)` uses `fast_decide(view)` for
   high-confidence situations (keeper positioning, chasing a loose ball,
   marking, close-range shots). No inference is spent.
2. **LLM layer** — ambiguous tactical moments go to Ollama with a tight prompt
   and a JSON-schema grammar. Ten agents are called in parallel.
3. **Validation layer** — `validate_command()` rejects impossible actions before
   physics sees them: `PASS`/`SHOOT` require possession, pass targets must be
   teammates, shots are aimed between the posts, tackles need a nearby holder,
   a player carrying the ball cannot "chase" it. Repairs are logged as
   `VALIDATION` events.

A response that misses the budget (or fails to parse) becomes `IDLE` for that
tick — the match never pauses. When a deterministic rule is available the
engine can keep playing via a logged `fast-fallback`.

### Python controllers, tools and memory

```python
from agentic_football import AgentCommand, CallableModel

def striker(view):
    me, ball = view["you"], view["ball"]
    if me["ball"]:
        return AgentCommand(type="SHOOT", target=[52.5, 0],
                            rationale="strike it first time")
    return AgentCommand(type="PRESS_BALL", target=[ball["x"], ball["y"]],
                        rationale="lead the press")

PlayerConfig(role="STR", model=CallableModel(striker))
```

`tools=[callable]` injects pure-Python state queries into the LLM prompt;
`AgentMemory(max_items=6)` carries short notes across ticks; `match.set_coach()`
injects human intent without directly commanding the autonomous agents.
See `examples/python_team.py` and `examples/hybrid_team.py`.

## Visualisation

`agentic-football play --ui` serves a dependency-free canvas dashboard at
`http://127.0.0.1:8000`:

- top-down striped pitch with boxes, centre circle and goals;
- players coloured by team with numbers, roles, stamina rings and velocity
  arrows; ball trail and possession highlight; floating command tags;
- live score, clock, tick counter, status, possession bars and team stats;
- scrolling match feed (goals, shots, validation repairs, timeouts, coach
  messages) and a full-screen goal banner;
- coach text channel per team, start/pause/reset controls and speed slider;
- snapshots streamed over `/ws` at ~20 Hz; `/api/state`, `/api/control`,
  `/api/coach` for programmatic control.

Replays use the same UI with frames read from the NDJSON log.

## Physics

`agentic_football/physics.py` implements a fixed 60 Hz 2D simulation:

- player acceleration, top speed and stamina drain/recovery; goalkeepers are
  constrained to their penalty area;
- ball rolling deceleration, kicks with distance-scaled power, aim jitter,
  possession capture (tighter for fast balls, wider for keepers), shield time
  after a kick so the kicker cannot immediately recapture;
- player-player separation, possession changes/tackles, goals, goal kicks and
  throw-ins, kickoff restarts after goals;
- seeded RNG for reproducible matches.

The pitch is 105 × 68 m; home attacks +x, away attacks -x. There is no offside
or VAR, and the simulation is 2D — deliberately simple so inference dominates
the behaviour, as in the AWS workshop.

## CLI reference

```
agentic-football models [--host http://localhost:11434]
agentic-football play [--home FILE] [--away FILE] [--duration SEC] [--tick SEC]
                      [--budget SEC] [--stagger SEC] [--fps N] [--seed N]
                      [--model NAME] [--scripted] [--ui] [--host ADDR] [--port N]
                      [--log FILE] [--speed X] [--warm] [--no-real-time]
agentic-football replay LOG [--host ADDR] [--port N] [--speed X]
```

## Project layout

```
agentic_football/
  agent.py        Agent / AgentMemory (programmable player API)
  models.py       OllamaModel, CallableModel, RandomModel, model discovery
  commands.py     AgentCommand schema, parser, validation control layer
  rules.py        deterministic fast decisions
  physics.py      60 Hz world simulation
  engine.py       parallel decision ticks, clock, events, NDJSON log, snapshots
  server.py       FastAPI + WebSocket + replay server
  ui/index.html   single-file broadcast dashboard
  cli.py          play / models / replay
examples/         prompt-tuned, python-only and hybrid teams
tests/            unittest suite (no Ollama required)
```

## Tests

```bash
python -m unittest discover -s tests -v
```

32 tests cover command parsing/validation, physics (goals, possession,
movement, restarts), engine lifecycle/timeouts/coach channel/logging and the
public API. They use `CallableModel`, so no Ollama daemon is needed.

## Troubleshooting

- **Every player times out.** Local models need more than 1 s. Raise
  `--budget`, raise `--tick`, increase `--stagger` so the two teams do not
  contend for the same Ollama server, put routine roles on `fast_rules=True`,
  or use `--scripted`. Preload with `--warm` (the first request loads the model).
- **Ollama HTTP 500 with a JSON schema.** Some builds reject union-heavy
  schemas; `OllamaModel` automatically retries in plain JSON mode and
  `AgentCommand.parse` still validates the output.
- **Dashboard shows "offline".** Install `websockets` (included in the
  dependencies) and make sure port 8000 is free.
- **No goals.** With all ten players calling a slow model on 2 s ticks, most
  commands will be IDLE. Use the fast rules or scripted mode, or a faster model.
