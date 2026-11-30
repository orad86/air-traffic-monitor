# sdr-aviation

Python (uv) project. RTL-SDR → `rtl_fm` (AM, 122.2 MHz LLHZ) → squelch → WAV → OpenAI transcription (Hebrew) → extraction → JSONL → FastAPI/Leaflet map.

- Code: `src/sdr_aviation/` (`cli.py`, `config.py`, `radio.py`; later `capture`, `squelch`, `transcribe`, `extract`, `geo`, `tracker`, `web/`).
- Config: `config.toml`; secrets in `.env` (never commit). Models via `TRANSCRIBE_MODEL`, `EXTRACT_MODEL`.
- Run tests: `uv run pytest`. Calibrate radio: `uv run sdr-aviation calibrate`.
- Runtime data (`data/audio`, `data/log`) is git-ignored.
- CVFR points come from `~/projects/ai-aero-tools/src/data/vfr-waypoints-il.ts` (export to `data/reference/`, step 3).
- Workflow: issue → feature branch → patch bump in `pyproject.toml` (and `__version__`) → PR with `Closes #N`.
