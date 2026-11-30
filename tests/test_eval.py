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
    assert abs(res["v"] - 1.0) < 1e-9          # clip 1 exact (0%), clip 2: 1 reference word vs 2 wrong words (200%)


def test_phonetic_words_equal_letters():
    assert ev.words("צ'רלי סיירה נובמבר עם הרוח") == ["csn", "עם", "הרוח"]
    assert ev.wer("CSN עם הרוח", "צ'רלי סיירה נובמבר עם הרוח") == 0
