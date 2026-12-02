import json
from types import SimpleNamespace

from sdr_aviation import pipeline, transcribe

CFG = {"transcribe": {"language": "he"}, "storage": {"audio_dir": "a", "log_dir": "l"}}


class FakeAPI:
    def __init__(self, text):
        self.calls = []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._create))
        self.text = text

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(text=f"  {self.text}  ")


def entry(root, name="062418"):
    wav = root / "a" / "2026-11-30" / f"{name}.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.write_bytes(b"RIFF")
    return {
        "id": f"2026-11-30T{name}Z",
        "ts_utc": "2026-11-30T06:24:18+00:00",
        "ts_local": "2026-11-30T08:24:18+02:00",
        "duration_s": 2.0,
        "audio": f"a/2026-11-30/{name}.wav",
    }


def test_transcribe_passes_hebrew_and_aviation_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "log_usage", lambda *a, **k: None)
    api = FakeAPI("שלום")
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"RIFF")
    assert transcribe.transcribe(wav, CFG, api) == "שלום"
    call = api.calls[0]
    assert call["language"] == "he" and "LLHZ" in call["prompt"]


def test_process_entry_logs_row_and_pending_skips_done(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "log_usage", lambda *a, **k: None)
    e = entry(tmp_path)
    (tmp_path / "l").mkdir()
    (tmp_path / "l" / "2026-11-30.jsonl").write_text(json.dumps(e) + "\n")
    assert pipeline.pending(CFG, tmp_path) == [e]
    row = pipeline.process_entry(e, CFG, FakeAPI("ג'ולייט וואן שלוש שמאל"), tmp_path)
    assert row["text"] == "ג'ולייט וואן שלוש שמאל"
    saved = json.loads((tmp_path / "l" / "2026-11-30.tx.jsonl").read_text())
    assert saved["id"] == e["id"] and saved["text"] == row["text"]
    assert pipeline.pending(CFG, tmp_path) == []


def test_prompt_has_alphabet_runway_and_hebrew_radio_words():
    p = transcribe.build_prompt()
    for w in ("צ'רלי", "וויסקי", "אחד אפס", "עם הרוח", "קיבלתי", "LLHZ"):
        assert w in p


def test_prompt_names_bazra_as_the_ctr_entry_and_exit_point():
    p = transcribe.build_prompt()
    assert "בצרה" in p and "הכניסה והיציאה" in p


def test_usage_today_counts_todays_calls_and_reads_only_new_lines(tmp_path, monkeypatch):
    import json
    from datetime import UTC, datetime, timedelta

    log = tmp_path / "usage.jsonl"
    monkeypatch.setattr(transcribe, "USAGE_LOG", log)
    today = datetime.now(UTC)
    rows = [{"ts": (today - timedelta(days=1)).isoformat(), "kind": "x"}, {"ts": today.isoformat(), "kind": "x"}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert transcribe.usage_today() == 1
    transcribe.log_usage("picture", "m")
    assert transcribe.usage_today() == 2
    with open(log, "a") as f:
        f.write('{"ts": "' + today.isoformat())  # a line still being written is not counted yet
    assert transcribe.usage_today() == 2


def test_worker_finishes_the_queue_on_close(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "process_entry", lambda e, cfg, context=None: {"text": "", **e})
    w = pipeline.Worker({}, on_result=seen.append)
    for i in range(3):
        w.submit({"id": i})
    assert w.close() == 0 and [r["id"] for r in seen] == [0, 1, 2]
