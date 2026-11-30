"""Spawn rtl_fm and stream AM-demodulated int16 PCM."""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator

import numpy as np

from .config import Radio


def rtl_fm_cmd(r: Radio) -> list[str]:
    exe = shutil.which("rtl_fm")
    if not exe:
        raise RuntimeError("rtl_fm not found. Install with: brew install librtlsdr")
    cmd = [exe, "-d", str(r.device), "-f", f"{r.frequency_mhz}M", "-M", "am",
           "-s", str(r.sample_rate), "-r", str(r.sample_rate), "-p", str(r.ppm), "-E", "dc"]
    if r.gain:
        cmd += ["-g", str(r.gain)]
    return cmd + ["-"]


def stream_blocks(r: Radio, block_s: float = 0.1) -> Iterator[np.ndarray]:
    """Yield float32 blocks in [-1, 1] of block_s seconds each until interrupted."""
    n = int(r.sample_rate * block_s)
    proc = subprocess.Popen(rtl_fm_cmd(r), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        assert proc.stdout
        while True:
            raw = proc.stdout.read(n * 2)
            if len(raw) < n * 2:
                raise RuntimeError("rtl_fm stopped (is the dongle busy or unplugged?)")
            yield np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    finally:
        # Close our end first: rtl_fm may be blocked writing into a full pipe and
        # would never see SIGTERM otherwise.
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def level_db(block: np.ndarray) -> float:
    """RMS level in dBFS."""
    rms = float(np.sqrt(np.mean(block**2)))
    return 20 * np.log10(max(rms, 1e-9))
