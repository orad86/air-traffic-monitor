import numpy as np

from sdr_aviation import config, radio


def test_level_db_full_scale_and_silence():
    assert abs(radio.level_db(np.ones(100, dtype=np.float32)) - 0.0) < 1e-6
    assert radio.level_db(np.zeros(100, dtype=np.float32)) < -150


def test_rtl_fm_cmd_uses_config(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/bin/rtl_fm")
    cmd = radio.rtl_fm_cmd(config.radio(config.load()))
    assert cmd[cmd.index("-f") + 1] == "125.6M"
    assert cmd[cmd.index("-M") + 1] == "am"
    assert cmd[-1] == "-"


def test_stream_closes_process_when_consumer_stops(monkeypatch):
    """Stopping iteration must not hang even if the child ignores SIGTERM."""
    import subprocess
    import sys
    import time

    child = [
        sys.executable,
        "-c",
        "import signal,sys,time;signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        "while True: sys.stdout.buffer.write(b'\\0'*3200); sys.stdout.buffer.flush()",
    ]
    monkeypatch.setattr(radio, "rtl_fm_cmd", lambda r: child)
    t = time.time()
    gen = radio.stream_blocks(config.radio(config.load()))
    next(gen)
    gen.close()
    assert time.time() - t < 10
