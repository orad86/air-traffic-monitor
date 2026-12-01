import httpx
import pytest

from sdr_aviation import config, servers, transcribe

CFG = config.load()


def local_cfg(**t):
    return CFG | {"transcribe": CFG["transcribe"] | {"backend": "whisper-server"} | t}


def test_local_transcribe_posts_to_whisper_server(tmp_path, monkeypatch):
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"RIFF")
    seen = {}

    def fake_post(url, **kw):
        seen["url"], seen["data"], seen["files"] = url, kw["data"], kw["files"]
        return httpx.Response(200, json={"text": "  שלום  "}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(transcribe, "log_usage", lambda *a, **k: None)
    assert transcribe.transcribe(wav, local_cfg()) == "שלום"
    assert seen["url"].endswith("/inference") and seen["data"]["language"] == "he" and "LLHZ" in seen["data"]["prompt"]


def test_commands_follow_config(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda n: f"/bin/{n}")
    assert servers.commands(CFG) == []                                   # cloud backends: nothing to start
    both = CFG | {"transcribe": CFG["transcribe"] | {"backend": "whisper-server"},
                  "picture": CFG["picture"] | {"backend": "llama-server"}}
    cmds = {n: (argv, url) for n, argv, url in servers.commands(both)}
    assert "-l" in cmds["whisper-server"][0] and cmds["whisper-server"][0][cmds["whisper-server"][0].index("--port") + 1] == "8083"
    assert cmds["llama-server"][1].endswith("/health") and "8084" in cmds["llama-server"][1]


def test_missing_binary_gives_install_hint(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda n: None)
    with pytest.raises(RuntimeError, match="brew install llama.cpp"):
        servers._exe("llama-server")


def test_llm_client_points_at_local_server():
    c = transcribe.llm_client(CFG | {"picture": CFG["picture"] | {"backend": "llama-server"}})
    assert "8084" in str(c.base_url)
