from fastapi.testclient import TestClient

from sdr_aviation import config
from sdr_aviation.picture import Tracker
from sdr_aviation.web.app import create_app


def test_state_and_page(tmp_path):
    cfg = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    client = TestClient(create_app(Tracker(cfg, root=tmp_path), root=tmp_path))
    s = client.get("/api/state").json()
    assert s["airport"]["icao"] == "LLHZ" and len(s["airport"]["runway"]) == 2 and len(s["airport"]["points"]) == 11
    assert s["aircraft"] == [] and s["feed"] == []
    assert "Air Traffic Monitor" in client.get("/").text


def test_snapshot_has_frequency_and_circuits_and_fonts_are_served(tmp_path):
    cfg = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    client = TestClient(create_app(Tracker(cfg, root=tmp_path), root=tmp_path))
    a = client.get("/api/state").json()["airport"]
    assert a["frequency"] == 125.6 and set(a["circuits"]) == {"10", "28"}
    r = client.get("/static/fonts/B612Mono-Regular.ttf")
    assert r.status_code == 200 and len(r.content) > 50_000
