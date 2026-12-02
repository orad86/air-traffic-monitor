"""Start/stop the local model servers (whisper.cpp and llama.cpp) used by the offline backends."""

from __future__ import annotations

import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from urllib.parse import urlparse

import httpx

from .config import ROOT


def commands(cfg: dict) -> list[tuple[str, list[str], str]]:
    """(name, argv, health-url) for every server the config asks for."""
    out = []
    t, p = cfg["transcribe"], cfg["picture"]
    if t.get("backend") == "whisper-server":
        u = urlparse(t["whisper_url"])
        out.append(
            (
                "whisper-server",
                [
                    _exe("whisper-server"),
                    "-m",
                    str(ROOT / t["whisper_model"]),
                    "-l",
                    t["language"],
                    "-t",
                    str(t.get("whisper_threads", 4)),
                    "--host",
                    u.hostname,
                    "--port",
                    str(u.port),
                    "--no-timestamps",
                ],
                t["whisper_url"],
            )
        )
    if p.get("backend") == "llama-server":
        u = urlparse(p["llama_url"])
        out.append(
            (
                "llama-server",
                [
                    _exe("llama-server"),
                    "-m",
                    str(ROOT / p["llama_model"]),
                    "-c",
                    str(p.get("llama_ctx", 4096)),
                    "--host",
                    u.hostname,
                    "--port",
                    str(u.port),
                    "--reasoning-budget",
                    "0",
                ],
                f"{u.scheme}://{u.netloc}/health",
            )
        )
    return out


def _exe(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(
            f"{name} not found. Install with: brew install {'whisper-cpp' if 'whisper' in name else 'llama.cpp'}"
        )
    return exe


def _up(url: str) -> bool:
    try:
        return httpx.get(url, timeout=2).status_code < 500
    except httpx.HTTPError:
        return False


@contextmanager
def local_servers(cfg: dict, log=print, timeout: float = 180):
    """Launch the configured local servers (skipping ones already running) and stop ours on exit."""
    procs: list[subprocess.Popen] = []
    if threading.current_thread() is threading.main_thread():
        # a plain `kill` (SIGTERM) must also stop the servers we started, not only Ctrl-C
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for name, argv, health in commands(cfg):
            if _up(health):
                log(f"{name}: already running")
                continue
            model = argv[argv.index("-m") + 1]
            if not (ROOT / model).exists() and not __import__("pathlib").Path(model).exists():
                raise RuntimeError(f"{name}: model file missing: {model}")
            log(f"starting {name} ...")
            procs.append(subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            t0 = time.time()
            while not _up(health):
                if procs[-1].poll() is not None:
                    raise RuntimeError(f"{name} exited at start-up")
                if time.time() - t0 > timeout:
                    raise RuntimeError(f"{name} did not become ready in {timeout:.0f}s")
                time.sleep(1)
        yield
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
