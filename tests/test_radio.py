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
