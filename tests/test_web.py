from fastapi.testclient import TestClient

from air_traffic_monitor import config
from air_traffic_monitor.picture import Tracker
from air_traffic_monitor.web.app import create_app
from tests.fakes import message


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


def test_audio_serves_only_wav_recordings(tmp_path):
    cfg = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    day = tmp_path / "data" / "audio" / "2026-12-01"
    day.mkdir(parents=True)
    (day / "094451.wav").write_bytes(b"RIFF....WAVE")
    (day / "094451.cu8").write_bytes(b"\x80" * 10)
    (day / "094451.cu8.json").write_text("{}")
    (tmp_path / "secret.wav").write_bytes(b"RIFF")
    client = TestClient(create_app(Tracker(cfg, root=tmp_path), root=tmp_path))
    assert client.get("/audio/2026-12-01/094451.wav").content == b"RIFF....WAVE"
    for path in (
        "2026-12-01/094451.cu8",
        "2026-12-01/094451.cu8.json",
        "../../secret.wav",
        "..%2F..%2Fsecret.wav",
        "2026-12-01/nope.wav",
    ):
        assert client.get(f"/audio/{path}").status_code == 404


def test_replay_control_needs_a_json_body(tmp_path):
    from air_traffic_monitor.replay import Replay

    cfg = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    t = Tracker(cfg, root=tmp_path)
    client = TestClient(create_app(t, root=tmp_path, replay=Replay(t, [message(0)], speed=10)))
    form = client.post("/api/replay", content='{"action": "pause"}', headers={"content-type": "text/plain"})
    assert form.status_code == 415
    assert client.post("/api/replay", json={"action": "speed", "speed": "fast"}).status_code == 422
    assert client.post("/api/replay", json={"action": "speed", "speed": 500}).status_code == 400
