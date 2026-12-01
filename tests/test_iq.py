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
