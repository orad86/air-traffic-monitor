from __future__ import annotations

from collections import deque

import numpy as np
import typer
from dotenv import load_dotenv

from . import config, radio

app = typer.Typer(help="RTL-SDR aviation monitor (LLHZ 125.6).", no_args_is_help=True)


@app.callback()
def _init() -> None:
    load_dotenv()


@app.command()
def calibrate(seconds: int = typer.Option(60, help="How long to run")) -> None:
    """Print live level, noise floor and headroom. Key the radio / wait for traffic to see it jump."""
    cfg = config.load()
    r = config.radio(cfg)
    window = deque(maxlen=int(cfg["squelch"]["noise_window_s"] / 0.1))
    typer.echo(f"Listening on {r.frequency_mhz} MHz (gain {r.gain}, ppm {r.ppm}) for {seconds}s. Ctrl-C to stop.")
    for i, block in enumerate(radio.stream_blocks(r)):
        db = radio.level_db(block)
        window.append(db)
        floor = float(np.percentile(window, 20))
        over = db - floor
        bar = "#" * max(0, min(40, int(over * 2)))
        typer.echo(f"level {db:6.1f} dBFS  floor {floor:6.1f}  +{over:5.1f} dB  {bar}")
        if i >= seconds * 10:
            break


@app.command()
def capture(seconds: float = typer.Option(0, help="Stop after this many seconds (0 = until Ctrl-C)")) -> None:
    """Listen and save each transmission as WAV + JSONL log line."""
    from .capture import run_capture

    cfg = config.load()
    r = config.radio(cfg)
    typer.echo(f"Capturing {r.frequency_mhz} MHz. Idle until a transmission is heard. Ctrl-C to stop.")
    try:
        n = run_capture(cfg, lambda e: typer.echo(
            f"{e['ts_local']}  {e['duration_s']:5.1f}s  peak {e['peak_db']:6.1f} dB  "
            f"(+{e['peak_db'] - e['floor_db']:.0f} over floor)  {e['audio']}"), seconds or None)
    except KeyboardInterrupt:
        n = -1
    typer.echo("Stopped." if n < 0 else f"Done: {n} transmission(s) saved.")


@app.command()
def run() -> None:
    """Capture + transcribe + dashboard (arrives in later steps)."""
    typer.echo("Not implemented yet: see issues #2-#4.")
    raise typer.Exit(1)
