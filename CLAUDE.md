# sdr-aviation

Python (uv) project. RTL-SDR → `rtl_fm` (AM, 125.6 MHz LLHZ) → squelch → WAV → OpenAI transcription (Hebrew) → extraction → JSONL → FastAPI/Leaflet map.

- Code: `src/sdr_aviation/` (`cli.py`, `config.py`, `radio.py`, `squelch.py` (pure adaptive squelch), `log.py` (WAV + raw IQ `.cu8` + sidecar + JSONL with `rf` metrics; `prune_iq`), `capture.py`, `transcribe.py` (OpenAI), `pipeline.py` (transcript log + background Worker); `iq.py` (own AM demod from raw IQ with offset tuning and optional sync detector; squelch uses RF power; `analyze`/`demod_clip` for saved `.cu8` clips), `evaluate.py` (labels + WER), `phonetic.py` (NATO alphabet, rule-based callsign hints + validation), `airport.py` (LLHZ geometry, runway 10/28), `picture.py` (session-aware LLM Tracker; state rebuilt by replaying `*.picture.jsonl`), `replay.py` (pausable SimClock + `Replay` controller with pause/speed/next/restart and an analysis cache, feeds a temp Tracker; `POST /api/replay`; the page follows `snapshot()['now']` so ages work in replay), `web/` (FastAPI + Leaflet page, polls `/api/state`)).
- Config: `config.toml`; secrets in `.env` (never commit). Models via `TRANSCRIBE_MODEL`, `EXTRACT_MODEL`.
- Run tests: `uv run pytest`. Calibrate radio: `uv run sdr-aviation calibrate`.
- Runtime data (`data/audio`, `data/log`) is git-ignored.
- LLHZ facts (circuit north of runway, 800 ft, point names) are in `docs/llhz-reference.md`; points + coordinates in `data/reference/llhz_points.json` (committed).
- Never read or print `.env`; tests use a fake OpenAI client.
- Workflow: issue → feature branch → patch bump in `pyproject.toml` (and `__version__`) → PR with `Closes #N`.
- LLHZ is on 125.6 MHz (not 122.2). Use tuner auto gain (`gain = 0`): measured ~14 dB more raw signal than fixed 20-40 on this dongle.
- `radio.stream_blocks` must close the rtl_fm pipe before terminating it, otherwise shutdown hangs.
- Runway is 10/28 (renamed from 11/29 in 2023; old numbers map to new). Chart TWR is 122.20 but we listen on 125.6.
- LLM output is applied by `Tracker._apply` (pure, testable); tests use `FakeAPI` in `tests/test_picture.py`.
- Transcription prompt must stay vocabulary-only (no example callsigns): weak audio makes models echo the prompt. Change defaults only after `eval` on labelled clips.
- Low-confidence analyses never update picture state (`Tracker._apply`).
- Local backends (`servers.py`, `SDR_CONFIG` env override): whisper.cpp + llama.cpp servers; defaults stay on OpenAI because local Hebrew ASR was clearly worse on our audio (see README). Weights live in git-ignored `models/`.
- `brew install llama.cpp` can break `whisper-cpp` (shared ggml): `brew reinstall whisper-cpp`.
- ATC conventions (from the user): callsigns = 3 phonetic letters mostly starting with C, often shortened to the last 2; a call ending with the callsign is mostly the pilot; tower wind goes with takeoff/landing clearances; runways spoken 1-0 / 2-8. Encoded in `phonetic.py`, the transcription prompt and `picture.SYSTEM`.
- gpt-transcribe API differs: `languages=[...]` (not `language`), `keywords=[...]`, context-style prompt in the audio language. `evaluate.run_variant` supports these. gpt-4o-transcribe shuts down 2027-02-26 (see README).
- UI: single file `web/static/index.html` (vanilla JS, Leaflet from unpkg, Esri dark tiles). Fonts are bundled under `web/static/fonts` and served at `/static`. Keep it minimal: amber = active only, no emoji, SVG icons. Leaflet gives markers a 12px box: keep `width:max-content` + `flex:none` on marker content. Headless check: `Google Chrome --headless=new --screenshot=out.png --window-size=1500,920 --virtual-time-budget=15000 URL`.
- Correction step (`correct.py`, off by default via `[transcribe] fuse`): 4 hypotheses (2x gpt-4o-transcribe, gpt-transcribe, denoised) fused by an LLM with active callsigns; needs the strong model (`FUSE_MODEL`, gpt-5.4), the mini one invents. Audio slow-down hurts; do not retry it.
- Audio quality is the main limit on transcription. Each clip keeps its raw IQ (`save_iq`); diagnose with `iq-info`, try demod changes with `redemod` / `eval --demod` before changing the live demodulator. Squelch carries raw bytes alongside audio blocks (`Segment.raw`).
- `tune_offset_hz` (40 kHz): dongle tuned below the target to keep the carrier off the DC spike; `AmDemod(shift_hz=...)` shifts it back. The `ppm` sign: carrier seen at +df Hz -> ppm += -df/f_MHz (`iq.analyze` -> `ppm_suggest`).
