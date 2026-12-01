import numpy as np

from sdr_aviation.iq import AmDemod

FS = 240_000


def am_iq(seconds, carrier_amp, tone=1000, depth=0.6, offset=2500, noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(FS * seconds)) / FS
    env = carrier_amp * (1 + depth * np.sin(2 * np.pi * tone * t))
    x = env * np.exp(2j * np.pi * offset * t) + noise * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))
    u = np.empty(2 * len(t))
    u[0::2], u[1::2] = x.real, x.imag
    return np.clip(u * 127.5 + 127.5, 0, 255).astype(np.uint8).tobytes()


def run(raw):
    d, outs, rfs = AmDemod(), [], []
    step = 48000
    for i in range(0, len(raw) - step + 1, step):
        a, rf = d.process(raw[i:i + step])
        outs.append(a), rfs.append(rf)
    return np.concatenate(outs), np.array(rfs)


def test_recovers_the_tone_despite_carrier_offset():
    a, _ = run(am_iq(2.0, 0.3))
    a = a[16000:]                                   # skip AGC settling
    f = np.fft.rfftfreq(len(a), 1 / 16000)
    assert abs(f[np.argmax(np.abs(np.fft.rfft(a)))] - 1000) < 30


def test_audio_level_is_independent_of_signal_strength():
    strong = run(am_iq(2.0, 0.5))[0][16000:].std()
    weak = run(am_iq(2.0, 0.05))[0][16000:].std()
    assert 0.7 < strong / weak < 1.4


def test_rf_level_tracks_signal_for_squelch():
    _, rf_sig = run(am_iq(1.0, 0.3))
    _, rf_noise = run(am_iq(1.0, 0.0))
    assert rf_sig.mean() - rf_noise.mean() > 15


# ---- offset tuning, sync detector, saved-clip tools --------------------------------------------------

from sdr_aviation import iq as iqmod


def tone_freq(a, sr=16000):
    f = np.fft.rfftfreq(len(a), 1 / sr)
    return f[np.argmax(np.abs(np.fft.rfft(a)))]


def test_offset_tuning_shifts_channel_to_dc_and_ignores_dc_spike():
    raw = np.frombuffer(am_iq(2.0, 0.3, offset=40_000 + 300), np.uint8).copy()
    raw[0::2] = np.clip(raw[0::2].astype(int) + 20, 0, 255)         # big DC spike at 0 Hz
    d, outs = AmDemod(shift_hz=40_000), []
    for i in range(0, len(raw) - 48000 + 1, 48000):
        outs.append(d.process(raw[i:i + 48000].tobytes())[0])
    a = np.concatenate(outs)[16000:]
    assert abs(tone_freq(a) - 1000) < 30


META = dict(rate=FS, target_mhz=125.6, ppm=0, tune_offset_hz=40_000)


def test_find_carrier_and_ppm_suggestion():
    m = iqmod.analyze(am_iq(1.0, 0.3, offset=40_000 + 251.2), META)
    assert abs(m["carrier_offset_hz"] - 251.2) < 2
    assert abs(m["ppm_suggest"] - (-251.2 / 125.6)) < 0.05
    assert m["carrier_db"] > 30 and m["adc_clip_pct"] == 0
    assert 0.3 < m["mod_depth_rms"] < 0.55                          # 0.6 sine depth -> rms ~0.42


def test_clipping_is_reported():
    assert iqmod.analyze(am_iq(0.5, 1.5, offset=40_000), META)["adc_clip_pct"] > 1


def test_demod_clip_afc_sync_recovers_tone():
    raw = am_iq(2.0, 0.05, offset=40_000 + 1700, noise=0.01)
    for params in ({}, dict(afc=True), dict(afc=True, detector="sync")):
        a = iqmod.demod_clip(raw, META, **params)
        assert len(a) == 32000
        assert abs(tone_freq(a[8000:]) - 1000) < 30, params


def test_sync_beats_envelope_on_a_weak_signal():
    raw = am_iq(3.0, 0.02, offset=40_000 + 900, noise=0.02, seed=3)
    t = np.arange(48000 - 8000) / 16000
    ref = np.sin(2 * np.pi * 1000 * t)

    def snr(a):
        a = a[8000:48000]
        k = np.dot(a, ref) / np.dot(ref, ref)                       # clean-tone part, rest is noise/distortion
        return 10 * np.log10(np.sum((k * ref) ** 2) / np.sum((a - k * ref) ** 2))

    env = snr(iqmod.demod_clip(raw, META, afc=True))
    sync = snr(iqmod.demod_clip(raw, META, afc=True, detector="sync"))
    assert sync > env
