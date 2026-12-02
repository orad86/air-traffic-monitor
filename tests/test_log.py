"""log.py: a recorded transmission on disk (WAV, raw IQ with its sidecar, the capture log entry) and IQ pruning."""

import json
from datetime import UTC, datetime

import numpy as np

from air_traffic_monitor import log
from air_traffic_monitor.config import Radio
from air_traffic_monitor.squelch import Segment
from tests.fakes import SR, am_iq, noise, voice


def segment() -> Segment:
    """A two-second transmission between quiet stretches, as the squelch returns it."""
    audio = np.concatenate([noise(0.5), voice(2), noise(0.3)])
    return Segment(audio, SR, datetime(2026, 1, 1, tzinfo=UTC), peak_db=-20.0, avg_db=-25.0, floor_db=-60.0)


def test_log_roundtrip(tmp_path):
    seg = segment()
    e = log.save_segment(seg, {"storage": {"audio_dir": "a", "log_dir": "l", "save_iq": True}}, root=tmp_path)
    assert (tmp_path / e["audio"]).exists()
    line = next((tmp_path / "l").glob("*.jsonl")).read_text()
    assert json.loads(line)["id"] == e["id"]


def test_save_segment_writes_iq_sidecar_and_metrics(tmp_path):
    r = Radio(
        frequency_mhz=125.6,
        gain=0,
        ppm=0,
        device=0,
        sample_rate=SR,
        iq_rate=240_000,
        channel_hz=6_500,
        tune_offset_hz=40_000,
    )
    seg = segment()
    seg.raw = am_iq(1.0, 0.3, offset=40_000 + 120)
    storage = {"audio_dir": "data/audio", "log_dir": "data/log", "save_iq": True}
    e = log.save_segment(seg, {"storage": storage}, tmp_path, radio=r)
    cu8 = tmp_path / e["iq"]
    assert cu8.read_bytes() == seg.raw and cu8.suffix == ".cu8"
    meta = json.loads((tmp_path / (e["iq"] + ".json")).read_text())
    assert meta["center_hz"] == 125_560_000 and meta["rate"] == 240_000 and meta["id"] == e["id"]
    assert abs(e["rf"]["carrier_offset_hz"] - 120) < 3
    assert "audio_rms_db" in e and e["audio_clip_pct"] == 0
    e2 = log.save_segment(seg, {"storage": {**storage, "save_iq": False}}, tmp_path / "b", radio=r)
    assert "iq" not in e2 and not list((tmp_path / "b").rglob("*.cu8"))


def test_prune_iq_keeps_recent_and_labelled(tmp_path):
    storage = {"audio_dir": "a", "log_dir": "l", "iq_keep_days": 7}
    for day, stamp in [("2026-11-01", "100000"), ("2026-11-01", "110000"), ("2026-11-30", "100000")]:
        d = tmp_path / "a" / day
        d.mkdir(parents=True, exist_ok=True)
        for suf in (".cu8", ".cu8.json", ".wav"):
            (d / (stamp + suf)).write_bytes(b"x")
    n = log.prune_iq(
        {"storage": storage}, tmp_path, keep_ids={"2026-11-01T110000Z"}, now=datetime(2026, 12, 1, tzinfo=UTC)
    )
    assert n == 1
    left = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.cu8*"))
    assert left == [
        "a/2026-11-01/110000.cu8",
        "a/2026-11-01/110000.cu8.json",
        "a/2026-11-30/100000.cu8",
        "a/2026-11-30/100000.cu8.json",
    ]
    assert (tmp_path / "a/2026-11-01/100000.wav").exists()
    assert log.prune_iq({"storage": {**storage, "iq_keep_days": 0}}, tmp_path) == 0
