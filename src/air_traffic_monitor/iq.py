"""AM demodulation from raw RTL-SDR IQ samples, plus offline tools for saved IQ clips.

rtl_fm's built-in AM path gives poor speech for transcription. Here we do it ourselves:
(shift the channel to DC) -> channel filter -> detector (envelope, or synchronous on the carrier phase) ->
divide by the slowly varying carrier level (a proper AGC, so loudness does not depend on signal strength) ->
voice band-pass -> decimate. The RF channel power is returned alongside the audio so the squelch can work on
the radio signal and not on the (normalised) audio.

Offset tuning: the dongle has a DC spike (and a higher noise floor) at 0 Hz. With `tune_offset_hz` the dongle
is tuned that far below the target, so the channel appears at +offset and is shifted down digitally
(`shift_hz`); the spike then falls outside the channel filter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

from .storage import read_json, sidecar_path


def to_complex(raw: bytes) -> np.ndarray:
    """Interleaved uint8 I/Q (rtl_sdr / .cu8) -> complex64 in about [-1, 1]."""
    u = np.frombuffer(raw, np.uint8).astype(np.float32) - 127.5
    return ((u[0::2] + 1j * u[1::2]) / 127.5).astype(np.complex64)


# Demodulator settings that redemod / eval --demod may change (the live channel width comes from [radio] channel_hz).
DEMOD_DEFAULTS = dict(
    channel_hz=6_500.0, voice_band=(250.0, 3_400.0), carrier_tau_s=0.4, detector="envelope", afc=False
)


class AmDemod:
    """AM demodulator for raw dongle IQ: shift the channel to DC, channel filter, envelope (or sync) detector,
    carrier removal, voice filter, decimate to audio."""

    def __init__(
        self,
        iq_rate: int = 240_000,
        out_rate: int = 16_000,
        channel_hz: float = DEMOD_DEFAULTS["channel_hz"],
        voice_band: tuple[float, float] = DEMOD_DEFAULTS["voice_band"],
        carrier_tau_s: float = DEMOD_DEFAULTS["carrier_tau_s"],
        shift_hz: float = 0.0,
        detector: str = DEMOD_DEFAULTS["detector"],
        sync_tau_s: float = 0.01,
    ):
        if iq_rate % out_rate:
            raise ValueError("iq_rate must be a multiple of out_rate")
        if detector not in ("envelope", "sync"):
            raise ValueError("detector must be 'envelope' or 'sync'")
        self.iq_rate, self.out_rate, self.decim = iq_rate, out_rate, iq_rate // out_rate
        self.shift_hz, self.detector, self.phase = float(shift_hz), detector, 0.0
        self.chan = signal.firwin(161, channel_hz, fs=iq_rate)
        self.voice = signal.firwin(511, voice_band, fs=iq_rate, pass_zero=False)
        self.a = float(np.exp(-1.0 / (carrier_tau_s * iq_rate)))
        self.b = float(np.exp(-1.0 / (sync_tau_s * iq_rate)))  # carrier-phase tracker (sync detector)
        self.z_chan = np.zeros(len(self.chan) - 1, dtype=np.complex128)
        self.z_voice = np.zeros(len(self.voice) - 1)
        self.z_car = None
        self.z_ph = None

    def process(self, raw: bytes) -> tuple[np.ndarray, float]:
        """raw: interleaved uint8 I/Q from rtl_sdr. Returns (float32 audio at out_rate, RF power in dBFS)."""
        return self.process_iq(to_complex(raw))

    def process_iq(self, iq: np.ndarray) -> tuple[np.ndarray, float]:
        """Demodulate one block of complex IQ; returns (audio samples, RF power of the block in dB)."""
        iq = iq.astype(np.complex128)
        iq -= iq.mean()  # remove the dongle's DC spike
        if self.shift_hz:  # bring the channel from +shift_hz to DC
            step = 2 * np.pi * self.shift_hz / self.iq_rate
            iq *= np.exp(-1j * (self.phase + step * np.arange(len(iq))))
            self.phase = (self.phase + step * len(iq)) % (2 * np.pi)
        y, self.z_chan = signal.lfilter(self.chan, 1.0, iq, zi=self.z_chan)
        if self.detector == "sync":  # project on the tracked carrier phase
            if self.z_ph is None:
                self.z_ph = np.array([y.mean() * self.b])
            c, self.z_ph = signal.lfilter([1 - self.b], [1, -self.b], y, zi=self.z_ph)
            env = np.real(y * np.conj(c)) / np.maximum(np.abs(c), 1e-9)
        else:
            env = np.abs(y)
        if self.z_car is None:
            self.z_car = np.array([env.mean() * self.a])
        carrier, self.z_car = signal.lfilter([1 - self.a], [1, -self.a], env, zi=self.z_car)
        audio = env / np.maximum(carrier, 1e-6) - 1.0
        audio, self.z_voice = signal.lfilter(self.voice, 1.0, audio, zi=self.z_voice)
        rf_db = 10 * np.log10(max(float(np.mean(np.abs(y) ** 2)), 1e-12))
        return audio[:: self.decim].astype(np.float32), rf_db


# ---- saved IQ clips -------------------------------------------------------------------------------------


def sidecar(cu8: Path) -> dict:
    """Metadata written next to a .cu8 file (see log.save_segment)."""
    return read_json(sidecar_path(cu8))


def find_carrier(iq: np.ndarray, rate: int, center_hz: float, search_hz: float = 8_000) -> tuple[float, float]:
    """Strongest spectral line within +-search_hz of center_hz. Returns (offset from center_hz in Hz, its height
    above the median of the search window in dB). Resolution is rate/len(iq) (about 0.2 Hz for 5 s)."""
    n = len(iq)
    power = np.abs(np.fft.fft((iq - iq.mean()) * np.hanning(n))) ** 2
    f = np.fft.fftfreq(n, 1 / rate)
    m = np.abs(f - center_hz) <= search_hz
    if not m.any():
        return 0.0, 0.0
    i = np.argmax(power[m])
    return float(f[m][i] - center_hz), float(10 * np.log10(power[m][i] / (np.median(power[m]) + 1e-20)))


def analyze(raw: bytes, meta: dict) -> dict:
    """Quality metrics for one clip of raw IQ. meta: rate, target_mhz, ppm, tune_offset_hz (the sidecar)."""
    u = np.frombuffer(raw, np.uint8)
    rate, off = int(meta["rate"]), float(meta.get("tune_offset_hz", 0))
    iq = to_complex(raw[: rate * 2 * 10])  # first 10 s is plenty and keeps the capture loop fast
    out = {
        "adc_rms_lsb": round(float(np.std(u.astype(np.float32))), 2),  # <~3: weak, quantisation-limited
        "adc_clip_pct": round(100 * float(np.mean((u == 0) | (u == 255))), 3),  # >0.1: overload, lower the gain
    }
    if len(iq) < rate // 10:
        return out
    df, cnr = find_carrier(iq, rate, off)
    # carrier seen at +df: the dongle tuned df too low -> it runs fast by df/f ppm on top of the ppm already applied
    out.update(
        carrier_offset_hz=round(df, 1),
        carrier_db=round(cnr, 1),
        ppm_suggest=round(float(meta.get("ppm", 0)) - df / float(meta["target_mhz"]), 1),
    )
    # modulation depth: rms of envelope/carrier - 1 after shifting the carrier to DC (low -> quiet speech)
    y = iq.astype(np.complex128) * np.exp(-2j * np.pi * (off + df) * np.arange(len(iq)) / rate)
    y = signal.lfilter(signal.firwin(161, 4_000, fs=rate), 1.0, y)[rate // 50 :]
    env = np.abs(y)
    out["mod_depth_rms"] = round(float(np.std(env) / (np.mean(env) + 1e-12)), 3)
    return out


def demod_clip(raw: bytes, meta: dict, out_rate: int = 16_000, **params) -> np.ndarray:
    """Demodulate a whole saved clip offline. params override DEMOD_DEFAULTS; afc=True first measures the carrier
    and centres it exactly (needed for detector='sync', which otherwise loses audio to the residual offset)."""
    p = {**DEMOD_DEFAULTS, **params}
    rate = int(meta["rate"])
    iq = to_complex(raw)
    shift = float(meta.get("tune_offset_hz", 0))
    if p["afc"]:
        shift += find_carrier(iq, rate, shift)[0]
    d = AmDemod(rate, out_rate, p["channel_hz"], tuple(p["voice_band"]), p["carrier_tau_s"], shift, p["detector"])
    block = rate // 10
    parts = [d.process_iq(iq[i : i + block])[0] for i in range(0, len(iq), block)]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)
