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
    for i, (_, db) in enumerate(radio.stream_levels(r)):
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


@app.command()
def label(newest_first: bool = True) -> None:
    """Listen to captured clips and type what was said (Enter = skip, q = quit). Builds data/eval/labels.jsonl."""
    import json
    import subprocess

    from .evaluate import load_labels, save_label

    cfg = config.load()
    log_dir = config.ROOT / cfg["storage"]["log_dir"]
    entries = [json.loads(l) for p in sorted(log_dir.glob("????-??-??.jsonl")) for l in p.read_text().splitlines() if l]
    done = load_labels()
    todo = [e for e in entries if e["id"] not in done][:: -1 if newest_first else 1]
    typer.echo(f"{len(done)} labelled, {len(todo)} to go. Type exactly what you hear (Hebrew/English). Enter = skip, r = replay, q = quit.")
    for e in todo:
        while True:
            subprocess.run(["afplay", str(config.ROOT / e["audio"])])
            text = typer.prompt(f"[{e['ts_local'][11:19]}] text", default="", show_default=False).strip()
            if text != "r":
                break
        if text == "q":
            break
        if text:
            save_label(e, text)


@app.command("local-servers")
def local_servers_cmd() -> None:
    """Start the local whisper.cpp / llama.cpp servers chosen in config.toml and keep them running."""
    import time

    from .servers import local_servers

    with local_servers(config.load(), log=typer.echo):
        typer.echo("Local servers ready. Ctrl-C to stop.")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


@app.command("eval")
def eval_cmd() -> None:
    """Score transcription variants (word error rate, lower is better) on the labelled clips."""
    from .evaluate import evaluate, load_labels

    n = len(load_labels())
    if n < 5:
        typer.echo(f"Only {n} labelled clip(s). Run `sdr-aviation label` first (aim for 20+).")
        raise typer.Exit(1)
    typer.echo(f"Scoring on {n} labelled clips...")
    for name, score in sorted(evaluate().items(), key=lambda kv: kv[1]):
        typer.echo(f"  {name:15} WER {score * 100:5.1f}%")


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


def _serve(tracker, host: str, port: int, replay=None) -> None:
    import uvicorn

    from .web.app import create_app

    uvicorn.run(create_app(tracker, replay=replay), host=host, port=port, log_level="warning")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Dashboard only: shows everything already analysed (no radio)."""
    from .picture import Tracker

    typer.echo(f"Dashboard on http://{host}:{port}")
    _serve(Tracker(config.load()), host, port)


@app.command()
def replay(
    speed: float = typer.Option(10, help="Simulated seconds per real second"),
    idle_cap: float = typer.Option(4, help="Longest real-time pause between calls (quiet stretches are skipped)"),
    day: str = typer.Option("", help="Only this UTC day, e.g. 2026-11-30 (default: everything)"),
    fresh: bool = typer.Option(False, "--fresh", help="Re-analyse the stored transcripts with the current rules (uses the LLM)"),
    retranscribe: bool = typer.Option(False, "--retranscribe", help="Transcribe every recording again with the current prompt, then analyse (uses the API)"),
    fuse: bool = typer.Option(False, "--fuse", help="With --retranscribe: use the correction step (several transcriptions fused by an LLM; ~6 API calls per call)"),
    host: str = "127.0.0.1", port: int = 8000,
) -> None:
    """Play the recorded traffic from the beginning on the dashboard, as if it were live."""
    import tempfile
    import threading
    from pathlib import Path

    from .picture import Tracker
    from .replay import Replay, load_captures, load_records, retranscribing_apply

    if fuse and not retranscribe:
        typer.echo("--fuse needs --retranscribe (the correction step works on the audio).")
        raise typer.Exit(2)
    cfg = config.load()
    records = load_captures(cfg, day=day or None) if retranscribe else load_records(cfg, day=day or None, fresh=fresh)
    if not records:
        typer.echo("Nothing to replay: no recorded analyses found. Run `run` or `analyze-log` first.")
        raise typer.Exit(1)
    tracker = Tracker(cfg, root=Path(tempfile.mkdtemp(prefix="sdr-replay-")))   # empty state, nothing written to real logs

    apply = tracker.ingest if fresh else None
    if retranscribe:
        from .transcribe import transcribe as transcribe_fn

        apply = retranscribing_apply(tracker, records, cfg, transcribe_fn, log=lambda m: typer.echo(m, err=True), fuse=fuse)

    ctrl = Replay(tracker, records, speed, idle_cap, apply=apply)

    def play() -> None:
        ctrl.run(wait_after_done=True)

    typer.echo(f"Replaying {len(records)} transmissions at {speed:g}x ({records[0]['ts_local'][:16]} .. {records[-1]['ts_local'][11:16]}). "
               f"Dashboard: http://{host}:{port}  (Ctrl-C to stop)")
    threading.Thread(target=play, daemon=True).start()
    _serve(tracker, host, port, replay=ctrl)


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

    from .servers import local_servers

    with local_servers(cfg, log=typer.echo):
        threading.Thread(target=listen, daemon=True).start()
        typer.echo(f"Listening on {config.radio(cfg).frequency_mhz} MHz. Dashboard: http://{host}:{port}  (Ctrl-C to stop)")
        _serve(tracker, host, port)
