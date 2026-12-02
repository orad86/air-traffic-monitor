from __future__ import annotations

from collections import deque
from datetime import UTC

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
    for i, (_, db, _raw) in enumerate(radio.stream_levels(r)):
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
    transcribe: bool = typer.Option(
        True, "--transcribe/--no-transcribe", help="Transcribe each transmission as it arrives"
    ),
) -> None:
    """Listen, save each transmission (WAV + JSONL) and log what was said."""
    from .capture import run_capture
    from .pipeline import Worker

    cfg = config.load()
    r = config.radio(cfg)
    worker = (
        Worker(
            cfg,
            on_result=lambda row: typer.echo(f"   {row['ts_local'][11:19]}  {row['text']}"),
            on_error=lambda e, err: typer.echo(f"   transcription failed for {e['audio']}: {err}", err=True),
        )
        if transcribe
        else None
    )

    def on_entry(e: dict) -> None:
        typer.echo(
            f"{e['ts_local']}  {e['duration_s']:5.1f}s  peak {e['peak_db']:6.1f} dB  "
            f"(+{e['peak_db'] - e['floor_db']:.0f} over floor)  {e['audio']}" + ("\n" + _rf(e) if _rf(e) else "")
        )
        if worker:
            worker.submit(e)

    typer.echo(f"Capturing {r.frequency_mhz} MHz{' + transcribing' if transcribe else ''}. Ctrl-C to stop.")
    try:
        n = run_capture(cfg, on_entry, seconds or None, on_traffic=_echo_traffic)
    except KeyboardInterrupt:
        n = -1
    if worker:
        worker.close()
    typer.echo("Stopped." if n < 0 else f"Done: {n} transmission(s) saved.")


def _echo_traffic(rec: dict) -> None:
    from . import transponder

    if rec.get("error"):
        typer.echo(f"   transponder burst failed: {rec['error']}", err=True)
    else:
        typer.echo(
            f"   1090 MHz: {len(rec['aircraft'])} aircraft"
            + ("  " + "; ".join(transponder.describe(a) for a in rec["aircraft"][:5]) if rec["aircraft"] else "")
        )


@app.command("xpdr-scan")
def xpdr_scan(seconds: float = typer.Option(0, help="Dwell on 1090 MHz (0 = [transponder] dwell_s)")) -> None:
    """One burst on 1090 MHz: print the transponder traffic around LLHZ. Stop `run`/`capture` first (one dongle)."""
    from . import transponder

    cfg = config.load()
    if seconds:
        cfg["transponder"]["dwell_s"] = seconds
    typer.echo(f"Listening on 1090 MHz for {cfg['transponder']['dwell_s']}s (gain {cfg['transponder']['gain']})...")
    rec = transponder.scan(cfg)
    reg = transponder.load_registry()
    typer.echo(f"{len(rec['aircraft'])} relevant aircraft ({len(reg)} 4X registrations known)")
    for a in rec["aircraft"]:
        typer.echo(
            f"  {a['hex']}  {transponder.describe(a)}  [{a.get('msgs', '?')} msgs, rssi {a.get('rssi', '?')}]"
            + (f"  reg {a['reg']}" if a.get("reg") else "")
        )


@app.command("xpdr-db-update")
def xpdr_db_update() -> None:
    """Refresh data/reference/4x_aircraft.json (hex -> registration) from the public tar1090-db."""
    from . import transponder

    typer.echo(
        f"{transponder.update_registry()} Israeli aircraft in {transponder.REGISTRY_PATH.relative_to(config.ROOT)}"
    )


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
    entries = [
        json.loads(line)
        for p in sorted(log_dir.glob("????-??-??.jsonl"))
        for line in p.read_text().splitlines()
        if line
    ]
    done = load_labels()
    todo = [e for e in entries if e["id"] not in done][:: -1 if newest_first else 1]
    typer.echo(
        f"{len(done)} labelled, {len(todo)} to go. Type exactly what you hear (Hebrew/English). Enter = skip, r = replay, q = quit."
    )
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
def eval_cmd(
    demod: bool = typer.Option(
        False,
        "--demod",
        help="Compare demodulator variants (re-demodulated from saved IQ) instead of transcription variants",
    ),
    xpdr: bool = typer.Option(
        False, "--xpdr", help="Compare with/without transponder traffic (only labelled clips that have traffic logged)"
    ),
) -> None:
    """Score transcription variants on the labelled clips: word error rate and callsign recall."""
    from .evaluate import DEMOD_VARIANTS, XPDR_VARIANTS, evaluate_detail, labels_with_iq, load_labels

    n = labels_with_iq() if demod else len(load_labels())
    if n < 5:
        what = "labelled clip(s) with saved IQ" if demod else "labelled clip(s)"
        typer.echo(f"Only {n} {what}. Capture with save_iq, then run `sdr-aviation label` (aim for 20+).")
        raise typer.Exit(1)
    typer.echo(
        f"Scoring on up to {n} labelled clips{' (re-demodulated from IQ)' if demod else ' that have transponder traffic' if xpdr else ''}..."
    )
    res = evaluate_detail(variants=DEMOD_VARIANTS if demod else XPDR_VARIANTS if xpdr else None)
    import math

    def by_wer(item: tuple[str, dict]) -> float:
        return math.inf if math.isnan(item[1]["wer"]) else item[1]["wer"]  # variants with no clips go last

    for name, d in sorted(res.items(), key=by_wer):
        typer.echo(
            f"  {name:20} WER {d['wer'] * 100:5.1f}%  callsigns found {d['callsign'] * 100:5.1f}%  ({d['n']} clips)"
        )


def _clip(arg: str):
    """A clip given as its id (2026-12-01T074423Z), or a path to its .wav or .cu8 -> (wav path, cu8 path)."""
    from pathlib import Path

    if (p := Path(arg)).suffix in (".wav", ".cu8"):
        p = p if p.is_absolute() else Path.cwd() / p
        return p.with_suffix(".wav"), p.with_suffix(".cu8")
    day, stamp = arg.rstrip("Z").split("T")
    wav = config.ROOT / config.load()["storage"]["audio_dir"] / day / f"{stamp}.wav"
    return wav, wav.with_suffix(".cu8")


def _rf(e: dict) -> str:
    rf = e.get("rf") or {}
    if "carrier_offset_hz" not in rf:
        return ""
    return (
        f"   rf: carrier {rf['carrier_offset_hz']:+.0f} Hz (+{rf['carrier_db']:.0f} dB)  mod {rf['mod_depth_rms']:.2f}  "
        f"adc {rf['adc_rms_lsb']:.1f} lsb  clip {rf['adc_clip_pct']:.2f}%  wav {e['audio_rms_db']:.0f} dB"
    )


@app.command("iq-info")
def iq_info(
    clips: list[str] = typer.Argument(None, help="Clip ids or .cu8/.wav paths (default: every clip with IQ on --day)"),
    day: str = typer.Option("", help="UTC day, e.g. 2026-12-01 (default: today)"),
) -> None:
    """RF diagnostics of saved IQ: carrier offset (and the ppm that would centre it), carrier strength,
    modulation depth, ADC level and clipping. Ends with the median suggested ppm."""
    import statistics
    from datetime import datetime

    from .iq import analyze, sidecar

    cfg = config.load()
    if clips:
        paths = [_clip(c)[1] for c in clips]
    else:
        d = day or datetime.now(UTC).strftime("%Y-%m-%d")
        paths = sorted((config.ROOT / cfg["storage"]["audio_dir"] / d).glob("*.cu8"))
    ppms = []
    typer.echo(f"{'clip':10} {'dur':>5} {'carrier Hz':>10} {'dB':>4} {'ppm':>6} {'mod':>5} {'adc lsb':>7} {'clip%':>6}")
    for p in paths:
        if not p.exists():
            typer.echo(f"{p.stem:10} no IQ saved")
            continue
        meta = sidecar(p)
        raw = p.read_bytes()
        m = analyze(raw, meta)
        if "carrier_offset_hz" not in m:
            continue
        if m["carrier_db"] >= 20:  # only trust clearly visible carriers for the ppm estimate
            ppms.append(m["ppm_suggest"])
        typer.echo(
            f"{p.stem:10} {len(raw) / 2 / meta['rate']:5.1f} {m['carrier_offset_hz']:+10.0f} {m['carrier_db']:4.0f} "
            f"{m['ppm_suggest']:6.1f} {m['mod_depth_rms']:5.2f} {m['adc_rms_lsb']:7.1f} {m['adc_clip_pct']:6.2f}"
        )
    if ppms:
        typer.echo(
            f"Median suggested ppm over {len(ppms)} clip(s) with a clear carrier: {statistics.median(ppms):.1f} "
            f"(set [radio] ppm; current {config.radio(cfg).ppm})"
        )


@app.command()
def redemod(
    clip: str = typer.Argument(..., help="Clip id (2026-12-01T074423Z) or path to its .wav/.cu8"),
    afc: bool = typer.Option(False, "--afc", help="Measure the carrier and centre it exactly first"),
    detector: str = typer.Option("envelope", help="envelope | sync (synchronous; use with --afc)"),
    channel_hz: float = typer.Option(6500, help="One-sided channel filter width"),
    band: tuple[float, float] = typer.Option((250, 3400), help="Voice band-pass, Hz"),
    agc_tau: float = typer.Option(0.4, help="Carrier AGC time constant, s"),
    out: str = typer.Option("", help="Output WAV (default: next to the clip, <stamp>.<variant>.wav)"),
    play: bool = typer.Option(False, "--play", help="Play the original and then the new audio"),
    transcribe: bool = typer.Option(False, "--transcribe", help="Transcribe the original and the new audio"),
) -> None:
    """Demodulate a saved clip again from its raw IQ with other settings, to compare by ear or transcription."""
    import subprocess
    from pathlib import Path

    from .iq import demod_clip, sidecar
    from .log import write_wav

    wav, cu8 = _clip(clip)
    if not cu8.exists():
        typer.echo(f"No IQ saved for {clip} ({cu8}). Only clips captured with save_iq = true have it.")
        raise typer.Exit(1)
    tag = (
        "-".join(
            filter(
                None,
                [
                    "afc" if afc else "",
                    detector if detector != "envelope" else "",
                    f"ch{channel_hz:g}" if channel_hz != 6500 else "",
                    f"band{band[0]:g}-{band[1]:g}" if tuple(band) != (250, 3400) else "",
                    f"agc{agc_tau:g}" if agc_tau != 0.4 else "",
                ],
            )
        )
        or "baseline"
    )
    dest = Path(out) if out else wav.with_name(f"{wav.stem}.{tag}.wav")
    x = demod_clip(
        cu8.read_bytes(),
        sidecar(cu8),
        16_000,
        afc=afc,
        detector=detector,
        channel_hz=channel_hz,
        voice_band=band,
        carrier_tau_s=agc_tau,
    )
    write_wav(dest, x, 16_000)
    typer.echo(f"Wrote {dest}")
    if play:
        for f in (wav, dest):
            if f.exists():
                typer.echo(f"playing {f.name}")
                subprocess.run(["afplay", str(f)])
    if transcribe:
        from .transcribe import transcribe as run

        cfg = config.load()
        if wav.exists():
            typer.echo(f"original: {run(wav, cfg)}")
        typer.echo(f"{tag + ':':9} {run(dest, cfg)}")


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
    bits = [
        b
        for b in (
            rec.get("phase"),
            rec.get("zone"),
            f"rwy {rec['runway']}" if rec.get("runway") else None,
            f"{rec['altitude_ft']:.0f}ft" if rec.get("altitude_ft") else None,
        )
        if b
    ]
    return f"   [{who}] {rec['summary_en']}  ({', '.join(bits)})" + (
        "  [RWY IN USE " + rec["runway_in_use"] + "]" if rec.get("runway_in_use") else ""
    )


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
        for r in tracker.ingest(row):
            typer.echo(_fmt(r))


@app.command("state-check")
def state_check(
    day: str = typer.Option("", help="Only this UTC day, e.g. 2026-12-01 (default: every stored day)"),
) -> None:
    """Replay the stored transcripts' aircraft state updates and list the impossible transitions (a jump the state graph or the
    transponder rules out). The measure of how often the history contains something impossible."""
    import json
    from datetime import datetime

    from . import aircraft, schema

    cfg = config.load()
    docs = []
    for p in sorted((config.ROOT / cfg["storage"]["log_dir"]).glob("????-??-??.transcript.jsonl")):
        if not day or p.name.startswith(day):
            docs += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
    ups = schema.state_updates(docs)
    bad = aircraft.check_updates(ups)
    typer.echo(f"{len(docs)} clip(s), {len(ups)} state update(s), {len(bad)} impossible transition(s)")
    for b in bad:
        typer.echo(f"  {datetime.fromtimestamp(b['ts'], UTC):%Y-%m-%d %H:%M:%S}  {b['callsign']}: {b['why']}")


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
    start: str = typer.Option(
        "", "--from", help="Start at this local time of the first day, e.g. 11:30 (default: from the beginning)"
    ),
    until: str = typer.Option(
        "", help="Stop at this local time of the first day, e.g. 11:30 (default: play everything)"
    ),
    fresh: bool = typer.Option(
        False, "--fresh", help="Re-analyse the stored transcripts with the current rules (uses the LLM)"
    ),
    retranscribe: bool = typer.Option(
        False,
        "--retranscribe",
        help="Transcribe every recording again with the current prompt, then analyse (uses the API)",
    ),
    fuse: bool = typer.Option(
        False,
        "--fuse",
        help="With --retranscribe: use the correction step (several transcriptions fused by an LLM; ~6 API calls per call)",
    ),
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Play the recorded traffic from the beginning on the dashboard, as if it were live."""
    import tempfile
    import threading
    from pathlib import Path

    from .picture import Tracker
    from .replay import Replay, from_local, load_captures, load_records, retranscribing_apply, until_local

    if fuse and not retranscribe:
        typer.echo("--fuse needs --retranscribe (the correction step works on the audio).")
        raise typer.Exit(2)
    cfg = config.load()
    records = load_captures(cfg, day=day or None) if retranscribe else load_records(cfg, day=day or None, fresh=fresh)
    if not records:
        typer.echo("Nothing to replay: no recorded analyses found. Run `run` or `analyze-log` first.")
        raise typer.Exit(1)
    if start:
        records = from_local(records, start)
    if until and records:
        records = until_local(records, until)
    if not records:
        typer.echo("Nothing recorded in that time range.")
        raise typer.Exit(1)
    temp = tempfile.TemporaryDirectory(prefix="sdr-replay-")  # removed when the replay ends
    tracker = Tracker(cfg, root=Path(temp.name) / "live", xpdr_root=config.ROOT)  # empty state, no real logs written

    # Analysing a clip (speech-to-text + LLM) takes real seconds. So with --fresh/--retranscribe every clip is analysed UP FRONT
    # on a separate tracker (progress shown on the dashboard), then played from the cache at the chosen speed.
    prep = Tracker(cfg, root=Path(temp.name) / "prep", xpdr_root=config.ROOT) if (fresh or retranscribe) else None
    apply = prep.ingest if fresh else None
    if retranscribe:
        from .transcribe import transcribe_clip as transcribe_fn  # every call of a clip, like the live pipeline

        apply = retranscribing_apply(
            prep, records, cfg, transcribe_fn, log=lambda m: typer.echo(m, err=True), fuse=fuse
        )

    ctrl = Replay(tracker, records, speed, idle_cap)

    def analyse(rec: dict):
        from .replay import arrival

        prep.clock = lambda a=arrival(rec): a  # the simulated moment of this clip (roster, context)
        return apply(rec)

    def play() -> None:
        if apply:
            ctrl.prepare(analyse, log=lambda m: typer.echo(m, err=True))
        ctrl.run(wait_after_done=True)

    typer.echo(
        f"Replaying {len(records)} transmissions at {speed:g}x ({records[0]['ts_local'][:16]} .. {records[-1]['ts_local'][11:16]}). "
        f"Dashboard: http://{host}:{port}  (Ctrl-C to stop)"
    )
    threading.Thread(target=play, daemon=True).start()
    with temp:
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

    worker = Worker(
        cfg,
        on_result=on_result,
        on_error=lambda e, err: typer.echo(f"   failed for {e['audio']}: {err}", err=True),
        tracker=tracker,
    )

    def listen() -> None:
        try:
            run_capture(
                cfg,
                on_traffic=_echo_traffic,
                on_entry=lambda e: (
                    typer.echo(
                        f"{e['ts_local']}  {e['duration_s']:.1f}s  +{e['peak_db'] - e['floor_db']:.0f} dB  {e['audio']}"
                        + ("\n" + _rf(e) if _rf(e) else "")
                    ),
                    worker.submit(e),
                ),
            )
        except Exception as err:
            typer.echo(f"Radio stopped: {err}", err=True)

    from .servers import local_servers

    with local_servers(cfg, log=typer.echo):
        threading.Thread(target=listen, daemon=True).start()
        typer.echo(
            f"Listening on {config.radio(cfg).frequency_mhz} MHz. Dashboard: http://{host}:{port}  (Ctrl-C to stop)"
        )
        try:
            _serve(tracker, host, port)
        finally:
            typer.echo("Finishing the queued clips...")
            if left := worker.close():  # transcription + analysis of what was already captured
                typer.echo(f"{left} clip(s) not transcribed yet: run `sdr-aviation transcribe-log` later.", err=True)
