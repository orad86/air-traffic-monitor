from types import SimpleNamespace

from sdr_aviation import evaluate as ev


def test_wer_basics():
    assert ev.wer("אחד שתיים שלוש", "אחד שתיים שלוש") == 0
    assert abs(ev.wer("a b c d", "a x c") - 0.5) < 1e-9          # 1 substitution + 1 deletion
    assert ev.wer("Charlie-Sierra, November!", "charlie sierra november") == 0
    assert ev.wer("", "") == 0 and ev.wer("", "x") == 1


def test_label_roundtrip_and_evaluate(tmp_path):
    for i, t in enumerate(["אחד שתיים", "שלוש"]):
        wav = tmp_path / "a" / f"{i}.wav"
        wav.parent.mkdir(exist_ok=True)
        wav.write_bytes(b"RIFF")
        ev.save_label({"id": f"id{i}", "audio": f"a/{i}.wav"}, t, tmp_path / "data/eval/labels.jsonl")
    api = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(text="אחד שתיים"))))
    res = ev.evaluate(tmp_path, {"v": dict(model="m", language="he", prompt=False, prep=False)}, api)
    assert abs(res["v"] - 0.5) < 1e-9          # clip 1 exact (0%), clip 2: one reference word, one wrong word (100%)


def test_phonetic_words_equal_letters():
    assert ev.words("צ'רלי סיירה נובמבר עם הרוח") == ["csn", "עם", "הרוח"]
    assert ev.wer("CSN עם הרוח", "צ'רלי סיירה נובמבר עם הרוח") == 0


def test_spoken_numbers_become_digits():
    assert ev.words("אחד אפס") == ["10"] and ev.words("אלף מאתיים") == ["1200"]
    assert ev.words("שלוש מאות") == ["300"] and ev.words("מספר שתיים") == ["מספר", "2"]
    assert ev.wer("שמאלה 1200 עם הרוח 10", "שמאלה אלף מאתיים עם הרוח אחד אפס") == 0


def test_split_on_pauses_separates_calls():
    import numpy as np

    from sdr_aviation import audio

    sr = 16000
    rng = np.random.default_rng(0)
    noise = lambda s: (rng.standard_normal(int(sr * s)) * 0.002).astype(np.float32)
    voice = lambda s: (0.2 * np.sin(2 * np.pi * 500 * np.arange(int(sr * s)) / sr)).astype(np.float32) + noise(s)
    x = np.concatenate([noise(0.5), voice(1.5), noise(1.0), voice(1.2), noise(0.5)])
    parts = audio.split_on_pauses(x, sr, gap_s=0.5)
    assert len(parts) == 2 and 1.5 < len(parts[0]) / sr < 2.2
    assert len(audio.split_on_pauses(x[: int(sr * 0.05)], sr)) == 1          # too short to split


def test_demod_variants_use_saved_iq_and_skip_clips_without_it(tmp_path):
    import json

    from tests.test_iq import am_iq

    for i in range(2):
        wav = tmp_path / "a" / f"{i}.wav"
        wav.parent.mkdir(exist_ok=True)
        wav.write_bytes(b"RIFF")
        ev.save_label({"id": f"id{i}", "audio": f"a/{i}.wav"}, "אחד", tmp_path / "data/eval/labels.jsonl")
    (tmp_path / "a/0.cu8").write_bytes(am_iq(0.5, 0.3, offset=40_000))
    (tmp_path / "a/0.cu8.json").write_text(json.dumps(dict(rate=240_000, target_mhz=125.6, ppm=0, tune_offset_hz=40_000)))
    seen = []

    def create(file, **kw):
        seen.append(file.read()[:4])
        return SimpleNamespace(text="אחד")

    api = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    res = ev.evaluate(tmp_path, {"d": dict(model="m", language="he", prompt=False, prep=False, demod=dict(afc=True))}, api)
    assert res["d"] == 0 and seen == [b"RIFF"] and ev.labels_with_iq(tmp_path) == 1
