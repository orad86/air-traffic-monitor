"""AM demodulation from raw RTL-SDR IQ samples.

rtl_fm's built-in AM path gives poor speech for transcription. Here we do it ourselves:
channel filter -> envelope -> divide by the slowly varying carrier level (a proper AGC, so loudness does not
depend on signal strength) -> voice band-pass -> decimate. The RF channel power is returned alongside the
audio so the squelch can work on the radio signal and not on the (normalised) audio.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


class AmDemod:
    def __init__(self, iq_rate: int = 240_000, out_rate: int = 16_000, channel_hz: float = 6_500,
                 voice_band: tuple[float, float] = (250.0, 3_400.0), carrier_tau_s: float = 0.4):
        if iq_rate % out_rate:
            raise ValueError("iq_rate must be a multiple of out_rate")
        self.iq_rate, self.out_rate, self.decim = iq_rate, out_rate, iq_rate // out_rate
        self.chan = signal.firwin(161, channel_hz, fs=iq_rate)
        self.voice = signal.firwin(511, voice_band, fs=iq_rate, pass_zero=False)
        self.a = float(np.exp(-1.0 / (carrier_tau_s * iq_rate)))
        self.z_chan = np.zeros(len(self.chan) - 1, dtype=np.complex128)
        self.z_voice = np.zeros(len(self.voice) - 1)
        self.z_car = None

    def process(self, raw: bytes) -> tuple[np.ndarray, float]:
        """raw: interleaved uint8 I/Q from rtl_sdr. Returns (float32 audio at out_rate, RF power in dBFS)."""
        u = np.frombuffer(raw, np.uint8).astype(np.float32) - 127.5
        iq = (u[0::2] + 1j * u[1::2]) / 127.5
        iq -= iq.mean()                                           # remove the dongle's DC spike
        y, self.z_chan = signal.lfilter(self.chan, 1.0, iq, zi=self.z_chan)
        env = np.abs(y)
        if self.z_car is None:
            self.z_car = np.array([env.mean() * self.a])
        carrier, self.z_car = signal.lfilter([1 - self.a], [1, -self.a], env, zi=self.z_car)
        audio = env / np.maximum(carrier, 1e-6) - 1.0
        audio, self.z_voice = signal.lfilter(self.voice, 1.0, audio, zi=self.z_voice)
        rf_db = 10 * np.log10(max(float(np.mean(np.abs(y) ** 2)), 1e-12))
        return audio[:: self.decim].astype(np.float32), rf_db
