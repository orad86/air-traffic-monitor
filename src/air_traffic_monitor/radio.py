"""Stream the tower frequency from the RTL-SDR dongle: raw IQ via rtl_sdr, AM-demodulated in iq.AmDemod. Also the
helpers that start and stop the dongle's command-line tools (rtl_sdr here, dump1090 in transponder.py)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from .config import Radio


def center_hz(radio: Radio) -> int:
    """Where the dongle is tuned: tune_offset_hz below the target, so the channel sits away from the DC spike."""
    return round(radio.frequency_mhz * 1e6 - radio.tune_offset_hz)


def require_exe(*names: str, install: str) -> str:
    """The path of the first of `names` found on PATH, else an error that says how to install it."""
    for name in names:
        if exe := shutil.which(name):
            return exe
    raise RuntimeError(f"{names[0]} not found. Install with: {install}")


@contextmanager
def spawned(cmd: list[str], stdout=subprocess.DEVNULL, popen=subprocess.Popen) -> Iterator[subprocess.Popen]:
    """Run a command for the duration of the block, then stop it: terminate, and kill if it has not exited after 3 s.
    Our end of its stdout pipe is closed FIRST: a tool blocked writing into a full pipe never sees SIGTERM otherwise
    (shutdown used to hang). stderr is discarded: rtl_sdr can print warnings for hours and a full pipe would stall
    it."""
    proc = popen(cmd, stdout=stdout, stderr=subprocess.DEVNULL)
    try:
        yield proc
    finally:
        if getattr(proc, "stdout", None):
            proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def rtl_sdr_cmd(radio: Radio) -> list[str]:
    """The rtl_sdr command line that writes raw 8-bit IQ to stdout."""
    exe = require_exe("rtl_sdr", install="brew install librtlsdr")
    cmd = [exe, "-d", str(radio.device), "-f", str(center_hz(radio)), "-s", str(radio.iq_rate), "-p", str(radio.ppm)]
    if radio.gain:
        cmd += ["-g", str(radio.gain)]
    return cmd + ["-"]


def stream_demod(radio: Radio, block_s: float = 0.1) -> Iterator[tuple[np.ndarray, float, bytes]]:
    """Yield (audio block float32 at r.sample_rate, RF channel power dBFS, the raw IQ bytes) until stopped."""
    from .iq import AmDemod

    cmd = rtl_sdr_cmd(radio)
    demod = AmDemod(radio.iq_rate, radio.sample_rate, radio.channel_hz, shift_hz=radio.tune_offset_hz)
    n = int(radio.iq_rate * block_s) * 2
    with spawned(cmd, stdout=subprocess.PIPE) as proc:
        while True:
            raw = proc.stdout.read(n)
            if len(raw) < n:
                raise RuntimeError("rtl_sdr stopped (is the dongle busy or unplugged?)")
            yield (*demod.process(raw), raw)
