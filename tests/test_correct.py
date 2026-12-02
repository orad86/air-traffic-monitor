import json
from datetime import UTC
from types import SimpleNamespace

import numpy as np

from sdr_aviation import audio, config, correct, pipeline

CFG = config.load()


class FakeAPI:
    def __init__(self, fused=None):
        self.calls, self.fused = [], fused or {"text": "צ'רלי וויסקי קילו עם הרוח", "confidence": "high"}
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._tr))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _tr(self, **kw):
        self.calls.append(("tr", kw))
        text = {"gpt-transcribe": "צ'רלי וויסקי עם הרוח"}.get(kw["model"], "צ'רלי וויסקי קילו עם הרוח")
        return SimpleNamespace(text=text)

    def _chat(self, **kw):
        self.calls.append(("chat", kw))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.fused)))],
            usage=SimpleNamespace(total_tokens=1),
        )


def make_wav(path):
    rng = np.random.default_rng(0)
    path.write_bytes(audio.to_wav_bytes((rng.standard_normal(16000) * 0.05).astype(np.float32), 16000).getvalue())
    return path


def test_hypotheses_use_both_systems_and_are_distinct(tmp_path, monkeypatch):
    monkeypatch.setattr(correct, "log_usage", lambda *a, **k: None)
    wav = make_wav(tmp_path / "x.wav")
    api = FakeAPI()
    hyps = correct.hypotheses(wav, CFG, api, repeats=2)
    assert hyps == ["צ'רלי וויסקי קילו עם הרוח", "צ'רלי וויסקי עם הרוח"]  # the two identical 4o runs collapse to one
    kinds = [kw["model"] for k, kw in api.calls]
    assert sorted(kinds) == ["gpt-4o-transcribe"] * 3 + [
        "gpt-transcribe"
    ]  # 2 normal + 1 noise-reduced + the newer model
    second = next(kw for k, kw in api.calls if kw["model"] == "gpt-transcribe")
    assert second["languages"] == ["he", "en"] and "בצרה" in second["keywords"] and "language" not in second


def test_fuse_sends_context_and_rules_and_returns_text(monkeypatch):
    monkeypatch.setattr(correct, "log_usage", lambda *a, **k: None)
    api = FakeAPI()
    out = correct.fuse(["א", "ב"], known=["CWK", "CSN"], recent=["קודם"], api=api)
    assert out == {"text": "צ'רלי וויסקי קילו עם הרוח", "confidence": "high"}
    msgs = api.calls[0][1]["messages"]
    assert "NEVER invent" in msgs[0]["content"]
    assert "CWK, CSN" in msgs[1]["content"] and "1. א" in msgs[1]["content"] and "- קודם" in msgs[1]["content"]


def test_fuse_skips_the_llm_when_there_is_nothing_to_fuse_and_never_returns_empty():
    api = FakeAPI()
    assert correct.fuse([], api=api)["text"] == "" and correct.fuse(["רק אחד"], api=api)["text"] == "רק אחד"
    assert api.calls == []
    empty = FakeAPI({"text": "  ", "confidence": "low"})
    assert correct.fuse(["א", "ב"], api=empty) == {
        "text": "א",
        "confidence": "low",
    }  # an empty answer falls back to hypothesis 1


def test_process_entry_with_fusion_stores_raw_hypotheses_and_fused_text(tmp_path, monkeypatch):
    monkeypatch.setattr(correct, "log_usage", lambda *a, **k: None)
    (tmp_path / "a" / "2026-11-30").mkdir(parents=True)
    make_wav(tmp_path / "a" / "2026-11-30" / "x.wav")
    cfg = CFG | {"transcribe": CFG["transcribe"] | {"fuse": True}, "storage": {"audio_dir": "a", "log_dir": "l"}}
    entry = {
        "id": "2026-11-30T062418Z",
        "ts_utc": "2026-11-30T06:24:18+00:00",
        "ts_local": "",
        "duration_s": 1.0,
        "audio": "a/2026-11-30/x.wav",
    }
    api = FakeAPI()
    row = pipeline.process_entry(entry, cfg, api, tmp_path, context={"known": ["CWK"], "recent": []})
    assert row["text"] == "צ'רלי וויסקי קילו עם הרוח" and row["fusion_confidence"] == "high"
    assert len(row["hypotheses"]) == 2 and row["text_raw"] == row["hypotheses"][0]
    assert (
        "CWK" in next(kw for k, kw in api.calls if k == "chat")["messages"][1]["content"]
    )  # active callsigns reached the LLM


def test_tracker_correction_context_lists_active_callsigns_and_recent_calls(tmp_path):
    from tests.test_picture import FakeAPI as PicAPI
    from tests.test_picture import make, row

    t, _ = make(tmp_path)
    t.ingest(row(1, "צ'רלי וויסקי קילו עם הרוח"), PicAPI({"callsign": "CWK", "phase": "circuit"}))
    t.ingest(row(2, "צ'רלי סיירה נובמבר"), PicAPI({"callsign": "CSN", "phase": "inbound", "confidence": "low"}))
    from datetime import datetime

    t.clock = lambda: datetime(2026, 11, 30, 6, 10, tzinfo=UTC)  # ten minutes after the sample calls
    ctx = t.correction_context()
    assert ctx["known"] == ["CWK"] and ctx["recent"] == [
        "צ'רלי וויסקי קילו עם הרוח"
    ]  # low-confidence calls are not trusted as context


def test_replay_fusion_path_uses_hypotheses_context_and_ingests(monkeypatch):
    from sdr_aviation import replay

    seen = {}

    class T:
        def correction_context(self):
            return {"known": ["CWK"], "recent": ["x"]}

        def ingest(self, row):
            seen["row"] = row
            return row

    monkeypatch.setattr(correct, "hypotheses", lambda path, cfg, api=None, **k: ["א", "ב"])
    monkeypatch.setattr(
        correct,
        "fuse",
        lambda hyps, known=None, recent=None, **k: (
            seen.update(known=known) or {"text": "מתוקן", "confidence": "medium"}
        ),
    )
    apply = replay.retranscribing_apply(T(), [{"id": "r1", "audio": "a.wav", "ts_utc": "t"}], CFG, None, fuse=True)
    out = apply({"id": "r1", "audio": "a.wav", "ts_utc": "t"})
    apply.pool.shutdown()
    assert out["text"] == "מתוקן" and out["hypotheses"] == ["א", "ב"] and seen["known"] == ["CWK"]


def test_build_user_lists_transponder_traffic():
    from sdr_aviation.correct import build_user

    u = build_user(
        ["a", "b"],
        known=["CWC"],
        traffic=[{"hex": "7394e3", "callsign": "CWC", "type": "C152", "alt_ft": 650, "trend": "climbing", "age_s": 20}],
    )
    assert u.startswith("TRANSPONDER TRAFFIC") and "CWC (C152), 650 ft climbing, 20s ago" in u
    assert "TRANSPONDER" not in build_user(["a", "b"], known=["CWC"])


def test_stt_hints_only_when_asked():
    from sdr_aviation import transcribe

    base = transcribe.build_prompt()
    assert "בקרבת השדה" not in base and transcribe.build_prompt([]) == base  # vocabulary only by default
    p = transcribe.build_prompt(["CWK"])
    assert p.startswith(base.rstrip()) and "בקרבת השדה כעת" in p and "צ'רלי וויסקי קילו" in p.split("בקרבת השדה")[1]
