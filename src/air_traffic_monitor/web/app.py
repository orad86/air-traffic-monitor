"""Dashboard server: static page + JSON state + recorded audio."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import ROOT
from ..picture import Tracker

STATIC = Path(__file__).parent / "static"


class ReplayControl(BaseModel):
    """Body of POST /api/replay."""

    action: Literal["pause", "play", "toggle", "speed", "next", "restart"]
    speed: float | None = None


def require_json(request: Request) -> None:
    """Only same-origin pages can send application/json without a CORS preflight: this keeps other sites from
    driving the replay with a plain cross-site POST."""
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise HTTPException(415, "send the body as application/json")


def create_app(tracker: Tracker, root: Path = ROOT, replay=None) -> FastAPI:
    """The FastAPI app: the dashboard page, /api/state, /api/replay (replay only) and /audio (WAV only)."""
    app = FastAPI(title="Air Traffic Monitor")
    audio = (root / "data" / "audio").resolve()
    app.mount("/static", StaticFiles(directory=STATIC), name="static")  # fonts and Leaflet, bundled: works offline

    @app.get("/api/state")
    def state() -> dict:
        return tracker.snapshot()

    @app.get("/audio/{path:path}")
    def recording(path: str) -> FileResponse:
        """A recorded clip. Only WAV files under data/audio: the raw IQ and its sidecars stay private."""
        file = (audio / path).resolve()
        if file.suffix.lower() != ".wav" or not file.is_relative_to(audio) or not file.is_file():
            raise HTTPException(404, "no such recording")
        return FileResponse(file, media_type="audio/wav")

    @app.post("/api/replay", dependencies=[Depends(require_json)])
    def control_replay(body: ReplayControl) -> dict:
        """pause | play | toggle | speed (with "speed": n) | next | restart. Only available during a replay."""
        if replay is None:
            raise HTTPException(404, "not a replay")
        try:
            return replay.control(body.action, body.speed)
        except ValueError as err:
            raise HTTPException(400, str(err)) from err

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
