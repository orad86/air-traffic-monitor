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
def capture(
    seconds: float = typer.Option(0, help="Stop after this many seconds (0 = until Ctrl-C)"),
    transcribe: bool = typer.Option(True, "--transcribe/--no-transcribe", help="Transcribe each transmission as it arrives"),
) -> None:
    """Listen, save each transmission (WAV + JSONL) and log what was said."""
    from .capture import run_capture
    from .pipeline import Worker

    cfg = config.load()
    r = config.radio(cfg)
    worker = Worker(
        cfg,
        on_result=lambda row: typer.echo(f"   {row['ts_local'][11:19]}  {row['text']}"),
        on_error=lambda e, err: typer.echo(f"   transcription failed for {e['audio']}: {err}", err=True),
    ) if transcribe else None

    def on_entry(e: dict) -> None:
        typer.echo(f"{e['ts_local']}  {e['duration_s']:5.1f}s  peak {e['peak_db']:6.1f} dB  "
                   f"(+{e['peak_db'] - e['floor_db']:.0f} over floor)  {e['audio']}")
        if worker:
            worker.submit(e)

    typer.echo(f"Capturing {r.frequency_mhz} MHz{' + transcribing' if transcribe else ''}. Ctrl-C to stop.")
    try:
        n = run_capture(cfg, on_entry, seconds or None)
    except KeyboardInterrupt:
        n = -1
    if worker:
        worker.close()
    typer.echo("Stopped." if n < 0 else f"Done: {n} transmission(s) saved.")


@app.command()
def transcribe(wav: str) -> None:
    """Transcribe one WAV file and print the text (nothing is logged)."""
    from pathlib import Path

    from .transcribe import transcribe as run

    typer.echo(run(Path(wav), config.load()))


@app.command("transcribe-log")
def transcribe_log() -> None:
    """Transcribe every captured transmission that has no transcript yet."""
    from .pipeline import pending, process_entry

    cfg = config.load()
    todo = pending(cfg)
    typer.echo(f"{len(todo)} transmission(s) to transcribe")
    for e in todo:
        row = process_entry(e, cfg)
        typer.echo(f"{row['ts_local'][11:19]}  {row['text']}")


@app.command()
def run() -> None:
    """Capture + transcribe + dashboard (arrives in later steps)."""
    typer.echo("Not implemented yet: see issues #2-#4.")
    raise typer.Exit(1)
