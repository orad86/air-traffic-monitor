"""Shared test setup: isolate every test from the live machine.

- `config.load()` reads the frozen `tests/config.toml`, so retuning the live `config.toml` never breaks a test.
- Model and config environment variables (often injected from `.env` by the editor) are removed.
- The API usage log goes to a temporary file instead of `data/log/usage.jsonl`.
- The CLI never loads the real `.env` (it holds the API key).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

TEST_CONFIG = Path(__file__).parent / "config.toml"

# Set before any test module is imported: several modules call config.load() at import time.
for _name in ("TRANSCRIBE_MODEL", "EXTRACT_MODEL", "OPENAI_API_KEY"):
    os.environ.pop(_name, None)
os.environ["SDR_CONFIG"] = str(TEST_CONFIG)


@pytest.fixture(autouse=True)
def _isolated_usage_log(tmp_path, monkeypatch):
    from air_traffic_monitor import transcribe

    monkeypatch.setattr(transcribe, "USAGE_LOG", tmp_path / "usage.jsonl")


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    from air_traffic_monitor import cli

    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
