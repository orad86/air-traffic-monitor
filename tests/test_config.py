import tomllib
from pathlib import Path

from air_traffic_monitor import config


def keys(path: Path) -> set[str]:
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    return {f"{section}.{k}" for section, table in doc.items() for k in table}


def test_the_test_config_has_exactly_the_keys_of_the_live_config():
    # code reads cfg[...] without defaults, so a key missing from either file is a crash waiting to happen
    assert keys(config.ROOT / "config.toml") == keys(Path(__file__).parent / "config.toml")


def test_model_names_come_from_the_environment_or_the_defaults(monkeypatch):
    assert config.model("transcribe") == "gpt-4o-transcribe" and config.model("extract") == "gpt-5.4"
    monkeypatch.setenv("EXTRACT_MODEL", "gpt-x")
    assert config.model("extract") == "gpt-x"
