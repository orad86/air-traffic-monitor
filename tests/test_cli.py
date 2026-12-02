"""cli.py: commands run end to end through Typer's CliRunner on a temporary data folder (no radio, no API, no .env)."""

from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from air_traffic_monitor import cli, storage

runner = CliRunner()


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A config whose data folders are absolute paths under tmp_path (they win over the project root)."""
    text = (Path(__file__).parent / "config.toml").read_text(encoding="utf-8")
    text = text.replace('audio_dir = "data/audio"', f'audio_dir = "{tmp_path}/audio"')
    text = text.replace('log_dir = "data/log"', f'log_dir = "{tmp_path}/log"')
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("SDR_CONFIG", str(tmp_path / "config.toml"))
    return tmp_path


def doc(clip: str, ts: str, updates: list[dict]) -> dict:
    """A stored transcript document with one aircraft message per update."""
    return {
        "clip": clip,
        "ts_utc": ts,
        "ts_local": ts,
        "duration_s": 3.0,
        "audio": "a.wav",
        "transmissions": [
            {
                "n": 1,
                "speaker": "aircraft",
                "t0_s": 0.0,
                "t1_s": 3.0,
                "messages": [
                    {"aircraft": [{"callsign": u["callsign"], "role": "sender"}], "text": u["state"]} for u in updates
                ],
            }
        ],
        "aircraft_updates": [u | {"messages": [i]} for i, u in enumerate(updates, 1)],
    }


def test_help_lists_the_commands_and_none_of_the_removed_ones(data):
    names = set(typer.main.get_command(cli.app).commands)
    assert {"run", "replay", "analyze-log", "state-check", "transcribe-log", "calibrate"} <= names
    assert not names & {"capture", "local-servers"}  # merged into run / removed in 0.0.25
    assert runner.invoke(cli.app, ["--help"]).exit_code == 0


def test_state_check_counts_impossible_transitions(data):
    log = storage.day_file({"storage": {"log_dir": f"{data}/log"}}, "2026-12-01", storage.TRANSCRIPT)
    storage.append_jsonl(
        log, doc("2026-12-01T090000Z", "2026-12-01T09:00:00+00:00", [{"callsign": "CWC", "state": "final"}])
    )
    storage.append_jsonl(
        log, doc("2026-12-01T090010Z", "2026-12-01T09:00:10+00:00", [{"callsign": "CWC", "state": "downwind"}])
    )
    result = runner.invoke(cli.app, ["state-check", "--day", "2026-12-01"])
    assert result.exit_code == 0, result.output
    assert "2 clip(s), 2 state update(s), 1 impossible transition(s)" in result.output
    assert "CWC: final -> downwind" in result.output


def test_replay_with_nothing_recorded_says_so(data):
    result = runner.invoke(cli.app, ["replay"])
    assert result.exit_code == 1 and "Nothing to replay" in result.output


def test_analyze_log_asks_before_many_paid_calls(data):
    log = storage.day_file({"storage": {"log_dir": f"{data}/log"}}, "2026-12-01", storage.TX)
    for i in range(cli.ASK_ABOVE + 1):
        storage.append_jsonl(log, {"id": f"2026-12-01T09{i:02d}00Z", "ts_local": "2026-12-01T11:00:00", "text": "x"})
    result = runner.invoke(cli.app, ["analyze-log"], input="n\n")
    assert result.exit_code == 1 and f"{cli.ASK_ABOVE + 1} transcript(s) to analyse" in result.output
    assert "Continue?" in result.output  # declined: no Tracker, no LLM call
