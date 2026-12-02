import pytest

from sdr_aviation import config, radio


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
