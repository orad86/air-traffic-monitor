"""audio.py: WAV I/O and cutting a clip into calls at pauses."""

import numpy as np

from air_traffic_monitor import audio
from tests.fakes import SR, noise, voice


def test_split_calls_cuts_in_the_middle_of_pauses_and_loses_no_sample():
    x = np.concatenate([voice(1.5), noise(1.2), voice(0.4), noise(1.0), voice(2.0), noise(0.5)])
    pieces = audio.split_calls(x, SR, gap_s=0.6)
    assert len(pieces) == 3
    assert sum(len(p) for p, *_ in pieces) == len(x)  # nothing trimmed: every sample is in a piece
    assert np.array_equal(np.concatenate([p for p, *_ in pieces]), x)  # and in order
    assert [round(p.speech_s, 1) for p in pieces] == [1.5, 0.4, 2.0]  # the 0.4 s readback is kept
    first_cut = len(pieces[0][0]) / SR
    assert 1.5 < first_cut < 2.7  # inside the 1.2 s pause (1.5 s .. 2.7 s)


def test_split_calls_keeps_a_phrase_together_across_a_short_pause():
    x = np.concatenate([voice(1.0), noise(0.3), voice(1.0), noise(0.5)])
    assert len(audio.split_calls(x, SR, gap_s=0.6)) == 1  # 0.3 s: within a call
    assert len(audio.split_calls(x, SR, gap_s=0.2)) == 2  # a stricter gap cuts there


def test_split_calls_skips_noise_only_pieces_but_not_short_speech():
    x = np.concatenate([noise(3.0), voice(1.0), noise(3.0)])
    assert len(audio.split_calls(x, SR, gap_s=0.6)) == 1  # leading/trailing noise stays attached, no empty piece
    only_noise = noise(4.0)
    assert len(audio.split_calls(only_noise, SR)) == 1  # never returns nothing: the clip is still transcribed


def test_split_calls_start_times_after_a_skipped_noise_piece():
    # call 1, a 0.1 s click (a noise-only piece, skipped), call 2: call 2 starts where it really is in the clip
    x = np.concatenate([voice(1.0), noise(1.0), voice(0.1), noise(1.0), voice(1.0)])
    calls = audio.split_calls(x, SR, gap_s=0.6)
    assert len(calls) == 2
    second = calls[1]
    start = round(second.start_s * SR)
    assert np.array_equal(x[start : start + len(second.audio)], second.audio)
    assert 2.1 < second.start_s < 3.1  # cut in the pause before call 2 (it starts at 3.1 s)


def test_split_calls_tiny_clip():
    assert len(audio.split_calls(noise(0.1), SR)) == 1
