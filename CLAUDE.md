# sdr-aviation

Python (uv) project. RTL-SDR → `rtl_fm` (AM, 125.6 MHz LLHZ) → squelch → WAV → OpenAI transcription (Hebrew) → extraction → JSONL → FastAPI/Leaflet map.

- Code: `src/sdr_aviation/` (`cli.py`, `config.py`, `radio.py`, `squelch.py` (pure adaptive squelch), `log.py` (WAV + JSONL), `capture.py`, `transcribe.py` (OpenAI), `pipeline.py` (transcript log + background Worker); later `extract` (callsign/position), `geo` (CVFR points), `tracker`, `web/`).
- Config: `config.toml`; secrets in `.env` (never commit). Models via `TRANSCRIBE_MODEL`, `EXTRACT_MODEL`.
- Run tests: `uv run pytest`. Calibrate radio: `uv run sdr-aviation calibrate`.
- Runtime data (`data/audio`, `data/log`) is git-ignored.
- CVFR points (later step) come from `~/projects/ai-aero-tools/src/data/vfr-waypoints-il.ts`: 173 points, 5-letter IDs, no Hebrew names.
- Never read or print `.env`; tests use a fake OpenAI client.
- Workflow: issue → feature branch → patch bump in `pyproject.toml` (and `__version__`) → PR with `Closes #N`.
- LLHZ is on 125.6 MHz (not 122.2). Use tuner auto gain (`gain = 0`): measured ~14 dB more raw signal than fixed 20-40 on this dongle.
- `radio.stream_blocks` must close the rtl_fm pipe before terminating it, otherwise shutdown hangs.
