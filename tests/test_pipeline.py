import json

from air_traffic_monitor import pipeline, transcribe
from tests.fakes import FakeAudio

CFG = {"transcribe": {"language": "he"}, "storage": {"audio_dir": "a", "log_dir": "l"}}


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


def test_process_entry_logs_row_and_pending_skips_done(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "log_usage", lambda *a, **k: None)
    e = entry(tmp_path)
    (tmp_path / "l").mkdir()
    (tmp_path / "l" / "2026-11-30.jsonl").write_text(json.dumps(e) + "\n")
    assert pipeline.pending(CFG, tmp_path) == [e]
    row = pipeline.process_entry(e, CFG, FakeAudio(pad=True, text="ג'ולייט וואן שלוש שמאל"), tmp_path)
    assert row["text"] == "ג'ולייט וואן שלוש שמאל"
    saved = json.loads((tmp_path / "l" / "2026-11-30.tx.jsonl").read_text())
    assert saved["id"] == e["id"] and saved["text"] == row["text"]
    assert pipeline.pending(CFG, tmp_path) == []


def test_worker_finishes_the_queue_on_close(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "process_entry", lambda e, cfg, hints=None: {"text": "", **e})
    w = pipeline.Worker({}, on_result=seen.append)
    for i in range(3):
        w.submit({"id": i})
    assert w.close() == 0 and [r["id"] for r in seen] == [0, 1, 2]


def test_worker_reports_a_failed_entry_and_keeps_going(monkeypatch):
    def process(entry, cfg, hints=None):
        if entry["id"] == 1:
            raise TimeoutError("API timeout")
        return {"text": "", **entry}

    seen, errors = [], []
    monkeypatch.setattr(pipeline, "process_entry", process)
    w = pipeline.Worker({}, on_result=seen.append, on_error=lambda entry, err: errors.append((entry["id"], str(err))))
    for i in range(3):
        w.submit({"id": i})
    assert w.close() == 0 and [r["id"] for r in seen] == [0, 2] and errors == [(1, "API timeout")]
