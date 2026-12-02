import io
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from air_traffic_monitor import config, radio
from tests.fakes import am_iq


def test_rtl_sdr_cmd_tunes_below_the_target(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/bin/rtl_sdr")
    r = config.radio(config.load())
    cmd = radio.rtl_sdr_cmd(r)
    assert cmd[cmd.index("-f") + 1] == str(round(r.frequency_mhz * 1e6 - r.tune_offset_hz))
    assert cmd[cmd.index("-s") + 1] == str(r.iq_rate) and cmd[-1] == "-"


@pytest.mark.slow
def test_stream_closes_process_when_consumer_stops(monkeypatch):
    """Stopping iteration must not hang even if the child ignores SIGTERM."""
    import sys
    import time

    child = [
        sys.executable,
        "-c",
        "import signal,sys,time;signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        "while True: sys.stdout.buffer.write(b'\\x80'*48000); sys.stdout.buffer.flush()",
    ]
    monkeypatch.setattr(radio, "rtl_sdr_cmd", lambda r: child)
    t = time.time()
    gen = radio.stream_demod(config.radio(config.load()))
    audio, level, raw = next(gen)
    assert len(raw) == 48000 and len(audio) == 1600
    gen.close()
    assert time.time() - t < 10


def test_stream_demod_yields_aligned_blocks_then_reports_a_stopped_dongle(monkeypatch):
    r = config.radio(config.load())
    data = io.BytesIO(am_iq(0.2, 0.3, offset=r.tune_offset_hz) + b"\x80" * 10)  # two 0.1 s blocks, then a stub

    @contextmanager
    def fake_spawned(cmd, stdout=None, popen=None):
        yield SimpleNamespace(stdout=data)

    monkeypatch.setattr(radio, "rtl_sdr_cmd", lambda radio_cfg: ["rtl_sdr"])
    monkeypatch.setattr(radio, "spawned", fake_spawned)
    gen = radio.stream_demod(r)
    for _ in range(2):
        audio, level, raw = next(gen)
        assert len(raw) == r.iq_rate // 10 * 2 and len(audio) == r.sample_rate // 10 and level > -60
    with pytest.raises(RuntimeError, match="rtl_sdr stopped"):
        next(gen)
