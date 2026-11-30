"""Dashboard server: static page + JSON state + recorded audio."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..config import ROOT
from ..picture import Tracker

STATIC = Path(__file__).parent / "static"


def create_app(tracker: Tracker, root: Path = ROOT) -> FastAPI:
    app = FastAPI(title="sdr-aviation")
    audio = root / "data" / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    app.mount("/audio", StaticFiles(directory=audio), name="audio")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")      # fonts, bundled so the page works offline

    @app.get("/api/state")
    def state() -> dict:
        return tracker.snapshot()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
