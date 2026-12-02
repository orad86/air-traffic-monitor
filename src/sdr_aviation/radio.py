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
    cmd = [
        exe,
        "-d",
        str(r.device),
        "-f",
        f"{r.frequency_mhz}M",
        "-M",
        "am",
        "-s",
        str(r.sample_rate),
        "-r",
        str(r.sample_rate),
        "-p",
        str(r.ppm),
        "-E",
        "dc",
    ]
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


def center_hz(r: Radio) -> int:
    """Where the dongle is tuned: tune_offset_hz below the target, so the channel sits away from the DC spike."""
    return round(r.frequency_mhz * 1e6 - r.tune_offset_hz)


def rtl_sdr_cmd(r: Radio) -> list[str]:
    exe = shutil.which("rtl_sdr")
    if not exe:
        raise RuntimeError("rtl_sdr not found. Install with: brew install librtlsdr")
    cmd = [exe, "-d", str(r.device), "-f", str(center_hz(r)), "-s", str(r.iq_rate), "-p", str(r.ppm)]
    if r.gain:
        cmd += ["-g", str(r.gain)]
    return cmd + ["-"]


def stream_demod(r: Radio, block_s: float = 0.1) -> Iterator[tuple[np.ndarray, float, bytes]]:
    """Yield (audio block float32 at r.sample_rate, RF channel power dBFS, the raw IQ bytes) via rtl_sdr."""
    from .iq import AmDemod

    cmd = rtl_sdr_cmd(r)
    demod = AmDemod(r.iq_rate, r.sample_rate, r.channel_hz, shift_hz=r.tune_offset_hz)
    n = int(r.iq_rate * block_s) * 2
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        assert proc.stdout
        while True:
            raw = proc.stdout.read(n)
            if len(raw) < n:
                raise RuntimeError("rtl_sdr stopped (is the dongle busy or unplugged?)")
            yield (*demod.process(raw), raw)
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def stream_levels(r: Radio) -> Iterator[tuple[np.ndarray, float, bytes | None]]:
    """(audio block, level dB used for squelch, raw IQ or None) for whichever backend is configured."""
    if r.backend == "rtl_fm":
        for b in stream_blocks(r):
            yield b, level_db(b), None
    else:
        yield from stream_demod(r)


def level_db(block: np.ndarray) -> float:
    """RMS level in dBFS."""
    rms = float(np.sqrt(np.mean(block**2)))
    return 20 * np.log10(max(rms, 1e-9))
