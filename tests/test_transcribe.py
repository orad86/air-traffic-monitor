"""transcribe.py: every call of a clip transcribed on its own, retries, invented calls, the speech prompt."""

import numpy as np

from air_traffic_monitor import audio, config
from air_traffic_monitor import transcribe as tr
from tests.fakes import SR, FakeAudio, noise, voice

CFG = config.load()


def clip_file(tmp_path, signal):
    p = tmp_path / "c.wav"
    p.write_bytes(audio.to_wav_bytes(signal, SR).getvalue())
    return p


def test_transcribe_clip_start_times_survive_a_skipped_piece(tmp_path):
    x = np.concatenate([voice(1.0), noise(1.0), voice(0.1), noise(1.0), voice(1.0)])
    _, extra = tr.transcribe_clip(clip_file(tmp_path, x), CFG, one=lambda p: "two words")
    real = [round(c.start_s, 2) for c in audio.split_calls(x, SR, CFG["transcribe"]["split_gap_s"])]
    assert [p["start_s"] for p in extra["pieces"]] == real
    assert extra["pieces"][-1]["start_s"] > 2.1  # after the skipped click, not shifted back by its length


def test_transcribe_clip_one_request_per_call_joined_in_order(tmp_path):
    x = np.concatenate([voice(1.5), noise(1.2), voice(0.4), noise(1.0), voice(2.0), noise(0.5)])
    wav = clip_file(tmp_path, x)
    answers = {}
    sizes = [len(p) for p, *_ in audio.split_calls(x, SR, 0.6)]
    for n, t in zip(sizes, ["first call", "קיבלתי רוג'ר", "third call here"]):
        answers[n] = t
    calls = []

    def one(path):
        n = len(audio.read_wav(path)[0])
        calls.append(n)
        return answers[n]

    text, extra = tr.transcribe_clip(wav, CFG, one=one)
    assert text == "first call\nקיבלתי רוג'ר\nthird call here"
    assert sorted(calls) == sorted(sizes)  # exactly one request per call
    assert [p["text"] for p in extra["pieces"]] == ["first call", "קיבלתי רוג'ר", "third call here"]
    assert extra["incomplete"] == 0 and extra["pieces"][1]["start_s"] > extra["pieces"][0]["start_s"]


def test_empty_piece_is_retried_and_the_better_answer_kept(tmp_path):
    x = np.concatenate([voice(1.5), noise(1.2), voice(1.5), noise(0.5)])
    wav = clip_file(tmp_path, x)
    seen = {}

    def one(path):
        n = len(audio.read_wav(path)[0])
        seen[n] = seen.get(n, 0) + 1
        if n == len(audio.split_calls(x, SR, 0.6)[1][0]):
            return "" if seen[n] == 1 else "second call recovered"  # the model dropped it the first time
        return "first call words"

    text, extra = tr.transcribe_clip(wav, CFG, one=one)
    assert text == "first call words\nsecond call recovered"
    assert extra["pieces"][1]["attempts"] == 2 and extra["incomplete"] == 0


def test_piece_that_stays_empty_is_flagged_incomplete(tmp_path):
    x = np.concatenate([voice(1.5), noise(1.2), voice(1.5), noise(0.5)])
    wav = clip_file(tmp_path, x)
    second = len(audio.split_calls(x, SR, 0.6)[1][0])
    attempts = []

    def one(path):
        n = len(audio.read_wav(path)[0])
        attempts.append(n)
        return "" if n == second else "first call words"

    text, extra = tr.transcribe_clip(wav, CFG | {"transcribe": {**CFG["transcribe"], "piece_retries": 2}}, one=one)
    assert text == "first call words" and extra["incomplete"] == 1 and extra["pieces"][1]["attempts"] == 3
    assert attempts.count(second) == 3  # 1 + 2 retries, then it is reported, not hidden


def test_short_speech_is_not_retried_forever(tmp_path):
    x = np.concatenate([noise(1.0), voice(0.3), noise(1.0)])  # 0.3 s: one word is plausible
    wav = clip_file(tmp_path, x)
    calls = []
    text, extra = tr.transcribe_clip(wav, CFG, one=lambda p: (calls.append(1), "קיבלתי")[1])
    assert text == "קיבלתי" and len(calls) == 1 and extra == {}


def test_single_call_clip_unchanged_and_split_can_be_disabled(tmp_path):
    x = np.concatenate([noise(0.5), voice(2.0), noise(0.5)])
    wav = clip_file(tmp_path, x)
    paths = []
    text, extra = tr.transcribe_clip(wav, CFG, one=lambda p: (paths.append(p), "one call here")[1])
    assert text == "one call here" and extra == {} and paths == [wav]  # the original file, no re-encoding
    x2 = np.concatenate([voice(1.5), noise(1.2), voice(1.5)])
    wav2 = clip_file(tmp_path, x2)
    off = CFG | {"transcribe": {**CFG["transcribe"], "split_calls": False}}
    calls = []
    tr.transcribe_clip(wav2, off, one=lambda p: (calls.append(p), "x y")[1])
    assert calls == [wav2]


def test_unreadable_wav_is_transcribed_as_is(tmp_path):
    p = tmp_path / "bad.wav"
    p.write_bytes(b"RIFF")
    assert tr.transcribe_clip(p, CFG, one=lambda path: "text") == ("text", {})


def test_plausible_words_for_the_speech():
    assert tr.plausible("צ'רלי ג'ולייט עם הרוח", 0.65)  # 4 words in 0.65 s of speech: real
    assert not tr.plausible(
        "צ'רלי גולף מייק, תבצע הקפה שמאלית.", 0.15
    )  # 6 words from 0.15 s: invented (seen 2026-12-01)
    assert tr.plausible("קיבלתי", 0.1) and tr.plausible("", 0.0)


def test_invented_call_from_a_tiny_piece_is_retried_then_dropped(tmp_path):
    x = np.concatenate([voice(2.0), noise(1.2), voice(0.15), noise(1.0)])
    wav = clip_file(tmp_path, x)
    tiny = len(audio.split_calls(x, SR, 0.4)[1][0])
    calls = []

    def one(path):
        n = len(audio.read_wav(path)[0])
        calls.append(n)
        return "צ'רלי גולף מייק, תבצע הקפה שמאלית" if n == tiny else "first call words here"

    text, extra = tr.transcribe_clip(wav, CFG | {"transcribe": {**CFG["transcribe"], "split_gap_s": 0.4}}, one=one)
    assert text == "first call words here"  # the invented callsign never reaches the analysis
    assert extra["pieces"][1]["text"] == "" and extra["pieces"][1]["rejected"].startswith("צ'רלי גולף מייק")
    assert (
        extra["rejected"] == 1
        and extra["incomplete"] == 0
        and calls.count(tiny) == 1 + CFG["transcribe"]["piece_retries"]
    )


def test_a_plausible_retry_replaces_an_invented_answer(tmp_path):
    x = np.concatenate([voice(2.0), noise(1.2), voice(0.15), noise(1.0)])
    wav = clip_file(tmp_path, x)
    tiny = len(audio.split_calls(x, SR, 0.4)[1][0])
    seen = []

    def one(path):
        n = len(audio.read_wav(path)[0])
        if n != tiny:
            return "first call words here"
        seen.append(n)
        return "Herzliya tower and VFR aircraft." if len(seen) == 1 else "קיבלתי"

    text, extra = tr.transcribe_clip(wav, CFG | {"transcribe": {**CFG["transcribe"], "split_gap_s": 0.4}}, one=one)
    assert text == "first call words here\nקיבלתי" and "rejected" not in extra["pieces"][1] and extra["rejected"] == 0


def test_transcribe_passes_hebrew_and_aviation_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "log_usage", lambda *a, **k: None)
    api = FakeAudio(pad=True, text="שלום")
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"RIFF")
    assert tr.transcribe(wav, CFG, api) == "שלום"
    call = api.calls[0]
    assert call["language"] == "he" and "LLHZ" in call["prompt"]


def test_prompt_has_alphabet_runway_and_hebrew_radio_words():
    p = tr.build_prompt()
    for w in ("צ'רלי", "וויסקי", "אחד אפס", "עם הרוח", "קיבלתי", "LLHZ"):
        assert w in p


def test_prompt_names_bazra_as_the_ctr_entry_and_exit_point():
    p = tr.build_prompt()
    assert "בצרה" in p and "הכניסה והיציאה" in p


def test_usage_today_counts_todays_calls_and_reads_only_new_lines(tmp_path, monkeypatch):
    import json
    from datetime import UTC, datetime, timedelta

    log = tmp_path / "usage.jsonl"
    monkeypatch.setattr(tr, "USAGE_LOG", log)
    today = datetime.now(UTC)
    rows = [{"ts": (today - timedelta(days=1)).isoformat(), "kind": "x"}, {"ts": today.isoformat(), "kind": "x"}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert tr.usage_today() == 1
    tr.log_usage("picture", "m")
    assert tr.usage_today() == 2
    with open(log, "a") as f:
        f.write('{"ts": "' + today.isoformat())  # a line still being written is not counted yet
    assert tr.usage_today() == 2
