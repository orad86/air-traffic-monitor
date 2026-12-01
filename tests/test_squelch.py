import json
from datetime import datetime, timezone

import numpy as np

from sdr_aviation import log
from sdr_aviation.squelch import Squelch

SR = 16000
CFG = dict(open_db=8.0, hang_s=1.0, min_duration_s=0.5, noise_window_s=30.0,
           preroll_s=0.5, warmup_s=1.0, close_margin_db=3.0, max_duration_s=60.0)
rng = np.random.default_rng(0)


def noise(sec, amp=0.001):
    return (rng.standard_normal(int(SR * sec)) * amp).astype(np.float32)


def voice(sec, amp=0.05):
    t = np.arange(int(SR * sec)) / SR
    return (amp * np.sin(2 * np.pi * 800 * t) + noise(sec)).astype(np.float32)


def run(signal):
    sq, out = Squelch(CFG, SR, clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc)), []
    n = SR // 10
    for i in range(0, len(signal) - n + 1, n):
        seg = sq.feed(signal[i:i + n])
        if seg:
            out.append(seg)
    return out


def test_detects_burst_and_ignores_noise():
    segs = run(np.concatenate([noise(5), voice(2), noise(4), voice(1.5), noise(4)]))
    assert len(segs) == 2
    assert 2.0 < segs[0].duration_s < 4.5          # burst + preroll + hang
    assert segs[0].peak_db - segs[0].floor_db > 20


def test_pure_noise_gives_nothing():
    assert run(noise(30)) == []


def test_short_click_dropped():
    assert run(np.concatenate([noise(5), voice(0.2), noise(4)])) == []


def test_startup_transient_ignored():
    assert run(np.concatenate([voice(0.5), noise(10)])) == []


def test_log_roundtrip(tmp_path):
    seg = run(np.concatenate([noise(5), voice(1), noise(3)]))[0]
    e = log.save_segment(seg, {"audio_dir": "a", "log_dir": "l"}, root=tmp_path)
    assert (tmp_path / e["audio"]).exists()
    line = next((tmp_path / "l").glob("*.jsonl")).read_text()
    assert json.loads(line)["id"] == e["id"]
