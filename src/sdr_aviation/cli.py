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


def _fmt(rec: dict) -> str:
    who = rec["speaker"] + (f" {rec['callsign']}" if rec.get("callsign") else "")
    bits = [b for b in (rec.get("phase"), rec.get("zone"), f"rwy {rec['runway']}" if rec.get("runway") else None,
                        f"{rec['altitude_ft']:.0f}ft" if rec.get("altitude_ft") else None) if b]
    return f"   [{who}] {rec['summary_en']}  ({', '.join(bits)})" + ("  [RWY IN USE " + rec["runway_in_use"] + "]" if rec.get("runway_in_use") else "")


@app.command("analyze-log")
def analyze_log() -> None:
    """Build the air picture from transcripts that have not been analysed yet (oldest first)."""
    from .picture import Tracker
    from .pipeline import pending_picture

    cfg = config.load()
    tracker = Tracker(cfg)
    todo = pending_picture(cfg)
    typer.echo(f"{len(todo)} transcript(s) to analyse")
    for row in todo:
        typer.echo(f"{row['ts_local'][11:19]}  {row['text']}")
        typer.echo(_fmt(tracker.ingest(row)))


def _serve(tracker, host: str, port: int) -> None:
    import uvicorn

    from .web.app import create_app

    uvicorn.run(create_app(tracker), host=host, port=port, log_level="warning")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Dashboard only: shows everything already analysed (no radio)."""
    from .picture import Tracker

    typer.echo(f"Dashboard on http://{host}:{port}")
    _serve(Tracker(config.load()), host, port)


@app.command()
def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Everything: capture -> transcribe -> air picture -> dashboard."""
    import threading

    from .capture import run_capture
    from .picture import Tracker
    from .pipeline import Worker

    cfg = config.load()
    tracker = Tracker(cfg)

    def on_result(rec: dict) -> None:
        typer.echo(_fmt(rec) if rec.get("_analysed") else f"   {rec['ts_local'][11:19]}  {rec['text']}")

    worker = Worker(cfg, on_result=on_result,
                    on_error=lambda e, err: typer.echo(f"   failed for {e['audio']}: {err}", err=True),
                    tracker=tracker)

    def listen() -> None:
        try:
            run_capture(cfg, lambda e: (typer.echo(f"{e['ts_local']}  {e['duration_s']:.1f}s  {e['audio']}"), worker.submit(e)))
        except Exception as err:
            typer.echo(f"Radio stopped: {err}", err=True)

    threading.Thread(target=listen, daemon=True).start()
    typer.echo(f"Listening on {config.radio(cfg).frequency_mhz} MHz. Dashboard: http://{host}:{port}  (Ctrl-C to stop)")
    _serve(tracker, host, port)
