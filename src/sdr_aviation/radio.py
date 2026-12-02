"""Stream the tower frequency from the RTL-SDR dongle: raw IQ via rtl_sdr, AM-demodulated in iq.AmDemod."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator

import numpy as np

from .config import Radio


def center_hz(r: Radio) -> int:
    """Where the dongle is tuned: tune_offset_hz below the target, so the channel sits away from the DC spike."""
    return round(r.frequency_mhz * 1e6 - r.tune_offset_hz)


def rtl_sdr_cmd(r: Radio) -> list[str]:
    """The rtl_sdr command line that writes raw 8-bit IQ to stdout."""
    exe = shutil.which("rtl_sdr")
    if not exe:
        raise RuntimeError("rtl_sdr not found. Install with: brew install librtlsdr")
    cmd = [exe, "-d", str(r.device), "-f", str(center_hz(r)), "-s", str(r.iq_rate), "-p", str(r.ppm)]
    if r.gain:
        cmd += ["-g", str(r.gain)]
    return cmd + ["-"]


def stream_demod(r: Radio, block_s: float = 0.1) -> Iterator[tuple[np.ndarray, float, bytes]]:
    """Yield (audio block float32 at r.sample_rate, RF channel power dBFS, the raw IQ bytes) until stopped."""
    from .iq import AmDemod

    cmd = rtl_sdr_cmd(r)
    demod = AmDemod(r.iq_rate, r.sample_rate, r.channel_hz, shift_hz=r.tune_offset_hz)
    n = int(r.iq_rate * block_s) * 2
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            raw = proc.stdout.read(n)
            if len(raw) < n:
                raise RuntimeError("rtl_sdr stopped (is the dongle busy or unplugged?)")
            yield (*demod.process(raw), raw)
    finally:
        # Close our end first: rtl_sdr may be blocked writing into a full pipe and would never see SIGTERM otherwise.
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
