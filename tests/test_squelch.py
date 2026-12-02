import json
from datetime import UTC, datetime

import numpy as np

from sdr_aviation import log
from sdr_aviation.squelch import Squelch

SR = 16000
CFG = dict(
    open_db=8.0,
    hang_s=1.0,
    min_duration_s=0.5,
    noise_window_s=30.0,
    preroll_s=0.5,
    warmup_s=1.0,
    close_margin_db=3.0,
    max_duration_s=60.0,
    tail_s=0.3,
)
rng = np.random.default_rng(0)


def noise(sec, amp=0.001):
    return (rng.standard_normal(int(SR * sec)) * amp).astype(np.float32)


def voice(sec, amp=0.05):
    t = np.arange(int(SR * sec)) / SR
    return (amp * np.sin(2 * np.pi * 800 * t) + noise(sec)).astype(np.float32)


def run(signal):
    sq, out = Squelch(CFG, SR, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC)), []
    n = SR // 10
    for i in range(0, len(signal) - n + 1, n):
        seg = sq.feed(signal[i : i + n])
        if seg:
            out.append(seg)
    return out


def test_detects_burst_and_ignores_noise():
    segs = run(np.concatenate([noise(5), voice(2), noise(4), voice(1.5), noise(4)]))
    assert len(segs) == 2
    assert 2.0 < segs[0].duration_s < 4.5  # burst + preroll + hang
    assert segs[0].peak_db - segs[0].floor_db > 20


def test_clip_keeps_preroll_speech_and_tail():
    # blocks 0-49 noise, 50-69 speech, then noise: the clip is the 5 pre-roll blocks, the speech and a 3-block tail
    signal = np.concatenate([noise(5), voice(2), noise(4)])
    sq = Squelch(CFG | {"tail_s": 0.3}, SR, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    n, segs = SR // 10, []
    for i in range(0, len(signal) - n + 1, n):
        if seg := sq.feed(signal[i : i + n], raw=(i // n).to_bytes(2, "big")):
            segs.append(seg)
    kept = [int.from_bytes(segs[0].raw[k : k + 2], "big") for k in range(0, len(segs[0].raw), 2)]
    assert kept == list(range(45, 73))
    assert len(segs[0].audio) == len(kept) * n


def test_rewarm_keeps_the_noise_floor():
    sq = Squelch(CFG, SR)
    n = SR // 10
    quiet = noise(5)
    for i in range(0, len(quiet) - n + 1, n):
        sq.feed(quiet[i : i + n])
    floor = sq.floor
    sq.rewarm()
    loud = voice(1.0, amp=0.5)  # retune transient during the new warm-up
    for i in range(0, len(loud) - n + 1, n):
        assert sq.feed(loud[i : i + n]) is None
    assert sq.floor == floor


def test_pure_noise_gives_nothing():
    assert run(noise(30)) == []


def test_short_click_dropped():
    assert run(np.concatenate([noise(5), voice(0.2), noise(4)])) == []


def test_startup_transient_ignored():
    assert run(np.concatenate([voice(0.5), noise(10)])) == []


def test_log_roundtrip(tmp_path):
    seg = run(np.concatenate([noise(5), voice(1), noise(3)]))[0]
    e = log.save_segment(seg, {"storage": {"audio_dir": "a", "log_dir": "l", "save_iq": True}}, root=tmp_path)
    assert (tmp_path / e["audio"]).exists()
    line = next((tmp_path / "l").glob("*.jsonl")).read_text()
    assert json.loads(line)["id"] == e["id"]


def test_raw_iq_stays_aligned_with_audio():
    sq, out = Squelch(CFG, SR, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC)), []
    sig = np.concatenate([noise(5), voice(2), noise(4)])
    n = SR // 10
    for k, i in enumerate(range(0, len(sig) - n + 1, n)):
        seg = sq.feed(sig[i : i + n], raw=k.to_bytes(4, "little") * 10)  # 40 bytes per block, tagged with its index
        if seg:
            out.append(seg)
    (seg,) = out
    blocks = [int.from_bytes(seg.raw[j : j + 4], "little") for j in range(0, len(seg.raw), 40)]
    assert len(blocks) == round(seg.duration_s * 10)
    assert blocks == list(range(blocks[0], blocks[0] + len(blocks)))  # contiguous, same span as the audio
    assert blocks[0] < 50 <= blocks[5]  # pre-roll included (voice starts at block 50)


def test_no_raw_without_iq():
    assert all(s.raw is None for s in run(np.concatenate([noise(5), voice(2), noise(4)])))


def test_save_segment_writes_iq_sidecar_and_metrics(tmp_path):
    from sdr_aviation.config import Radio
    from tests.test_iq import am_iq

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
    seg = run(np.concatenate([noise(5), voice(2), noise(4)]))[0]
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


def test_idle_seconds_and_rewarm():
    sq = Squelch(CFG, SR, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    n = SR // 10
    quiet = noise(6)
    idle = []
    for i in range(0, len(quiet) - n + 1, n):
        sq.feed(quiet[i : i + n])
        idle.append(sq.idle_s)
    assert idle[5] == 0.0 and idle[-1] > 4.0  # nothing counted during the 1 s warm-up, then it grows
    floor = sq.floor
    sq.rewarm()
    assert sq.idle_s == 0.0 and sq.floor == floor  # warm-up again, noise floor kept
    assert sq.feed(voice(0.3)[:n]) is None and not sq.active  # a loud block right after retuning is ignored


def test_idle_resets_while_a_call_is_open():
    sq = Squelch(CFG, SR, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    n = SR // 10
    sig = np.concatenate([noise(5), voice(2)])
    for i in range(0, len(sig) - n + 1, n):
        sq.feed(sig[i : i + n])
    assert sq.active and sq.idle_s == 0.0
