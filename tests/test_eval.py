from types import SimpleNamespace

from sdr_aviation import evaluate as ev


def test_wer_basics():
    assert ev.wer("אחד שתיים שלוש", "אחד שתיים שלוש") == 0
    assert abs(ev.wer("a b c d", "a x c") - 0.5) < 1e-9  # 1 substitution + 1 deletion
    assert ev.wer("Charlie-Sierra, November!", "charlie sierra november") == 0
    assert ev.wer("", "") == 0 and ev.wer("", "x") == 1


def test_label_roundtrip_and_evaluate(tmp_path):
    for i, t in enumerate(["אחד שתיים", "שלוש"]):
        wav = tmp_path / "a" / f"{i}.wav"
        wav.parent.mkdir(exist_ok=True)
        wav.write_bytes(b"RIFF")
        ev.save_label({"id": f"id{i}", "audio": f"a/{i}.wav"}, t, tmp_path / "data/eval/labels.jsonl")
    api = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=lambda **kw: SimpleNamespace(text="אחד שתיים")))
    )
    res = ev.evaluate_detail(tmp_path, {"v": dict(model="m", language="he", prompt=False, prep=None)}, api)
    assert abs(res["v"]["wer"] - 0.5) < 1e-9  # clip 1 exact (0%), clip 2: one reference word, one wrong word (100%)


def test_phonetic_words_equal_letters():
    assert ev.words("צ'רלי סיירה נובמבר עם הרוח") == ["csn", "עם", "הרוח"]
    assert ev.wer("CSN עם הרוח", "צ'רלי סיירה נובמבר עם הרוח") == 0


def test_spoken_numbers_become_digits():
    assert ev.words("אחד אפס") == ["10"] and ev.words("אלף מאתיים") == ["1200"]
    assert ev.words("שלוש מאות") == ["300"] and ev.words("מספר שתיים") == ["מספר", "2"]
    assert ev.wer("שמאלה 1200 עם הרוח 10", "שמאלה אלף מאתיים עם הרוח אחד אפס") == 0


def test_demod_variants_use_saved_iq_and_skip_clips_without_it(tmp_path):
    import json

    from tests.test_iq import am_iq

    for i in range(2):
        wav = tmp_path / "a" / f"{i}.wav"
        wav.parent.mkdir(exist_ok=True)
        wav.write_bytes(b"RIFF")
        ev.save_label({"id": f"id{i}", "audio": f"a/{i}.wav"}, "אחד", tmp_path / "data/eval/labels.jsonl")
    (tmp_path / "a/0.cu8").write_bytes(am_iq(0.5, 0.3, offset=40_000))
    (tmp_path / "a/0.cu8.json").write_text(
        json.dumps(dict(rate=240_000, target_mhz=125.6, ppm=0, tune_offset_hz=40_000))
    )
    seen = []

    def create(file, **kw):
        seen.append(file.read()[:4])
        return SimpleNamespace(text="אחד")

    api = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    res = ev.evaluate_detail(
        tmp_path, {"d": dict(model="m", language="he", prompt=False, prep=None, demod=dict(afc=True))}, api
    )
    assert res["d"]["wer"] == 0 and seen == [b"RIFF"] and ev.labels_with_iq(tmp_path) == 1


def test_callsign_recall():
    assert ev.callsign_runs("צ'רלי סיירה נובמבר עם הרוח 1200 QNH שלום") == ["csn"]
    assert ev.callsign_recall("CSN עם הרוח CWK", "צ'רלי סיירה נובמבר עם הרוח") == 0.5
    assert ev.callsign_recall("CSN", "צ'רלי סיירה נובמבר") == 1.0 and ev.callsign_recall("עם הרוח", "x") is None
    assert ev.callsign_recall("CSN CSN", "CSN") == 0.5  # multiset: heard once, said twice


def test_xpdr_variants_only_score_clips_with_traffic(tmp_path, monkeypatch):
    from sdr_aviation import config, transponder

    cfg = config.load()
    monkeypatch.setattr(
        ev,
        "load_labels",
        lambda path=None: {
            "a": {"id": "a", "audio": "data/audio/2026-12-01/090100.wav", "text": "CSN"},
            "b": {"id": "b", "audio": "data/audio/2026-12-01/150000.wav", "text": "CSN"},
        },
    )
    transponder.log_burst(
        {"ts": "2026-12-01T09:00:30+00:00", "aircraft": [{"hex": "x", "callsign": "CSN", "ga": True}]}, cfg, tmp_path
    )
    seen = []

    def fake(path, v, api=None, root=None):
        seen.append(path.name)
        return "צ'רלי סיירה נובמבר"

    monkeypatch.setattr(ev, "run_variant", fake)
    monkeypatch.setattr(
        ev, "clip_traffic", lambda path, root=None: transponder.traffic_at(ev.clip_ts(path), cfg, tmp_path)
    )
    out = ev.evaluate_detail(tmp_path, {"current": dict(ev.XPDR_VARIANTS["current"])})
    assert seen == ["090100.wav"] and out["current"]["n"] == 1 and out["current"]["callsign"] == 1.0


def test_clip_ts_from_path():
    from pathlib import Path

    assert ev.clip_ts(Path("data/audio/2026-11-30/064339.wav")).isoformat() == "2026-11-30T06:43:39+00:00"


def test_gpt_transcribe_variant_uses_its_own_api_shape(tmp_path):
    wav = tmp_path / "c.wav"
    wav.write_bytes(b"RIFF")
    seen = {}

    def create(file, **kw):
        seen.update(kw)
        return SimpleNamespace(text="x")

    api = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    ev.run_variant(wav, ev.VARIANTS["gpt-transcribe"], api, tmp_path)
    assert seen["model"] == "gpt-transcribe" and seen["languages"] == ["he", "en"] and "language" not in seen
    assert "צ'רלי" in seen["keywords"] and seen["prompt"] == ev.GPT_TRANSCRIBE_CONTEXT
