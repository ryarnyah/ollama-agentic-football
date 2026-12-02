"""FastAPI broadcast server for the live dashboard and NDJSON replays."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from .engine import Match

UI_FILE = Path(__file__).parent / "ui" / "index.html"


def create_app(match: Match) -> FastAPI:
    clients: set[WebSocket] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(_broadcast())
        yield
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    app = FastAPI(title="Ollama Agentic Football", lifespan=lifespan)
    app.state.match = match

    async def _broadcast() -> None:
        # Non-blocking polling keeps shutdown responsive (a blocking
        # to_thread(queue.get) would keep the executor alive forever).
        while True:
            try:
                frame = match.frames.get_nowait()
            except Exception:
                await asyncio.sleep(0.02)
                continue
            dead: list[WebSocket] = []
            for client in list(clients):
                try:
                    await client.send_json(frame)
                except Exception:
                    dead.append(client)
            for client in dead:
                clients.discard(client)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(UI_FILE, media_type="text/html")

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        try:
            if match.latest_frame:
                await ws.send_json(match.latest_frame)
            else:
                await ws.send_json(match.snapshot())
            while True:
                await ws.receive_text()  # keep the socket alive / accept pings
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            clients.discard(ws)

    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        return match.snapshot()

    @app.get("/api/events")
    async def events(limit: int = 50) -> list[dict[str, Any]]:
        return match.events[-max(1, min(limit, 200)):]

    @app.post("/api/control")
    async def control(payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).lower()
        if "speed" in payload:
            match.speed = max(0.05, min(8.0, float(payload["speed"])))
        if action == "start":
            if match.status in ("idle", "finished"):
                match.start()
            else:
                match.resume()
        elif action == "pause":
            match.pause()
        elif action in ("reset", "restart"):
            was_running = match.status == "running"
            match.reset()
            if action == "restart" or was_running:
                match.start()
        elif action == "stop":
            match.stop()
        else:
            return JSONResponse({"error": f"unknown action: {action}"}, status_code=400)
        return {"status": match.status, "speed": match.speed, "t": match._sim_t}

    @app.post("/api/coach")
    async def coach(payload: dict[str, Any]) -> dict[str, Any]:
        team = str(payload.get("team", ""))
        message = str(payload.get("message", ""))
        try:
            match.set_coach(team, message)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return {"team": team, "message": message}

    @app.get("/api/models")
    async def models() -> dict[str, str]:
        return {**match.home.models(), **match.away.models()}

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return match.current_config(detailed=True)

    @app.post("/api/config")
    async def set_config(payload: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "budget", "tick", "stagger", "speed", "timeout", "temperature",
            "top_p", "num_predict", "seed", "num_ctx", "think", "keep_alive",
            "warm_timeout", "memory", "memory_enabled", "fast_rules",
            "fast_threshold",
        }
        changes = {k: v for k, v in payload.items() if k in allowed}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            return JSONResponse({"error": f"unknown config keys: {unknown}"},
                                status_code=400)
        try:
            return match.configure(**changes)
        except (TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.post("/api/tactics")
    async def tactics(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            match.set_tactics(str(payload.get("team", "")),
                              str(payload.get("tactics", "")))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return {"tactics": dict(match.tactics)}

    @app.post("/api/formation")
    async def formation(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            match.set_formation(str(payload.get("team", "")),
                                str(payload.get("formation", "")))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return {"formations": {side: match.teams[side].formation
                               for side in ("home", "away")}}

    return app


def create_replay_app(log_path: str, *, speed: float = 1.0) -> FastAPI:
    """Serve a recorded NDJSON match as a scrub-free replay broadcast."""
    path = Path(log_path).expanduser()
    frames: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("kind") == "frame":
                frames.append(record["frame"])
    if not frames:
        raise ValueError(f"No frames found in {path}")

    state = {"paused": False, "speed": max(0.05, float(speed)), "index": 0}

    app = FastAPI(title="Ollama Agentic Football Replay")

    @app.on_event("startup")
    async def startup() -> None:
        app.state.task = asyncio.create_task(_replay())

    @app.on_event("shutdown")
    async def shutdown() -> None:
        app.state.task.cancel()

    async def _replay() -> None:
        while True:
            if state["paused"]:
                await asyncio.sleep(0.05)
                continue
            index = state["index"]
            frame = frames[index % len(frames)]
            for client in list(app.state.clients):
                try:
                    await client.send_json(frame)
                except Exception:
                    app.state.clients.discard(client)
            state["index"] = index + 1
            if index + 1 >= len(frames):
                state["index"] = 0
            next_index = state["index"]
            delay = max(0.0, frames[next_index]["t"] - frame["t"])
            await asyncio.sleep(min(0.5, delay) / state["speed"])

    app.state.clients = set()

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(UI_FILE, media_type="text/html")

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        await ws.accept()
        app.state.clients.add(ws)
        try:
            await ws.send_json(frames[state["index"] % len(frames)])
            while True:
                await ws.receive_text()
        except Exception:
            pass
        finally:
            app.state.clients.discard(ws)

    @app.get("/api/state")
    async def current() -> dict[str, Any]:
        return frames[state["index"] % len(frames)]

    @app.post("/api/control")
    async def control(payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).lower()
        if "speed" in payload:
            state["speed"] = max(0.05, min(8.0, float(payload["speed"])))
        if action == "pause":
            state["paused"] = True
        elif action in ("start", "resume", "restart"):
            if action == "restart":
                state["index"] = 0
            state["paused"] = False
        elif action == "reset":
            state["index"] = 0
        return {"status": "paused" if state["paused"] else "running",
                "speed": state["speed"]}

    return app
