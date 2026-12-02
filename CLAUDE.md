# Air Traffic Monitor

Live air picture of Herzliya (LLHZ) from its radio: RTL-SDR -> `rtl_sdr` raw IQ -> own AM demod (125.6 MHz) ->
squelch -> WAV -> OpenAI transcription (Hebrew) -> one LLM analysis per clip, checked by code -> JSONL ->
FastAPI/Leaflet map. Python with uv. README has the commands, data files and config; `CONTRIBUTING.md` the workflow
and style; `docs/design/*.md` the reasons and measurements. Read the design note before changing its area.

## Modules (`src/air_traffic_monitor/`)

- Capture: `radio.py` (`stream_demod`; `spawned`/`require_exe` start and stop every dongle tool), `iq.py` (AM demod
  with offset tuning, optional sync detector; `analyze`/`demod_clip` for saved `.cu8`), `squelch.py` (pure adaptive
  squelch on RF power), `capture.py` (`run_capture`, transponder bursts), `log.py` (WAV + raw IQ + sidecar + row;
  `prune_iq`), `audio.py` (WAV I/O, `split_calls`).
- Text: `transcribe.py` (OpenAI speech-to-text, `transcribe_clip`, `log_usage`), `pipeline.py` (transcript log +
  background Worker), `text.py` (words, apostrophes, `hamming`), `phonetic.py` (NATO alphabet, callsign rules,
  `supported`, `closest`), `waypoints.py`, `hebrew_numbers.py`, `evaluate.py` (labels, WER, `eval` variants).
- Picture: `picture.py` (`Tracker`: persistence, `ingest`, `apply`, `_apply_state`; rebuilt from
  `*.transcript.jsonl`), `prompt.py` (`system(cfg)` in titled sections, strict `SCHEMA`, `build_context`),
  `resolve.py` (pure checks of the model's answer), `schema.py` (clip -> transmissions -> messages; `partition_ok`,
  `flat_records`), `aircraft.py` (state machine: graph with minimum seconds, `validate`, `infer`, `project`),
  `view.py` (pure dashboard view), `airport.py` (geometry, runway 10/28), `transponder.py` (1090 MHz bursts,
  `traffic_at`), `replay.py` (`select_records`, `build`, `SimClock`, `Replay`).
- Shared: `config.py` (`load`, `model(kind)`), `storage.py` (the only JSONL reader/writer, day files, clip ids),
  `cli.py` (Typer), `web/` (`app.py` + single-file `static/index.html`).

## Workflow and checks

- Issue -> feature branch -> patch bump in `pyproject.toml` (the only version) -> `uv lock` -> docs -> commit with
  `Closes #N` -> PR. CI runs `uv sync --locked`, `ruff check`, `ruff format --check`, `pytest`.
- `uv run pytest`; tests use the frozen `tests/config.toml` and shared fakes in `tests/fakes.py` (`FakeChat` for the
  analysis LLM, schema-strict: it rejects keys the schema forbids; `FakeAudio` for speech-to-text). Test files never
  import each other.
- `tests/test_golden.py` pins a whole Tracker session: a refactor must leave it unchanged; an intended change
  regenerates it with `UPDATE_GOLDEN=1` and the PR explains the diff. `tests/test_stt_prompt.py` pins the speech
  prompt byte for byte.
- `config.toml` is the ONLY source of tunables: code reads `cfg[...]`, never `.get(key, default)`; a new key goes into
  both config files (`tests/test_config.py` checks they match). `SDR_CONFIG` selects another config file.
- Style: ruff, 120 columns. Names say what they hold (`plane`, `callsign`, `sighting`, `update`, `record`);
  one-letter names only in comprehensions, counters and DSP math; every public function has a docstring.

## Never / do not

- Never read or print `.env`; never commit it. Tests use fakes, never the network or the real `.env`.
- `radio.stream_demod` must close the `rtl_sdr` pipe before terminating it, otherwise shutdown hangs.
- Radio: LLHZ is on 125.6 MHz (chart TWR 122.20 is not what we listen to). Voice uses tuner auto gain (`gain = 0`,
  ~14 dB more signal than fixed 20-40). **1090 MHz needs fixed gain 49.6: auto hears nothing.** Use dump1090-fa, not
  `rtl_adsb`. Runway is 10/28 (11/29 before 2023; old numbers map to new).
- Change the live demodulator only after `redemod` / `eval --demod` on saved IQ.
- The speech prompt stays vocabulary-only (no example callsigns: weak audio makes models echo the prompt). Change it,
  or the transcription defaults, only after `eval` on labelled clips. `stt_hints` stays off until `eval --xpdr`
  shows a gain.
- Every call of a clip is transcribed separately (`transcribe_clip`): never drop short pieces (a < 0.5 s readback is
  real), never trust a single whole-clip run. Implausibly wordy tiny pieces are invented (`transcribe.plausible`).
- Do not retry audio slow-down (callsigns found 44% -> 11%). Do not re-add the `rtl_fm` backend, local
  whisper.cpp/llama.cpp, or the fuse correction step without a new `eval` (`docs/experiments.md`).
- A clip is NOT one record: transmissions -> messages -> aircraft. The model must reproduce the pieces' words exactly
  (`partition_ok`); corrections go only in `aircraft.callsign`. Do not copy text/ts/audio between stages; derive them.
- A callsign must be supported by the words (`phonetic.supported`) whenever the message spells one (>= 2 letters; a
  lone "Charlie" counts for nothing), even for a known aircraft.
- The transponder roster CONFIRMS, it does not gate: never reject a spoken callsign because no burst saw it, and
  never re-assign a CLEAN callsign (3 letters, first in `phonetic.CALLSIGN_FIRST`) to a known aircraft one letter
  away. Only garbled ones are snapped. Only a sighting NEWER than the state's evidence decides air/ground and
  altitude (`picture._newer`, `view.merge_transponder`).
- Low-confidence analyses never change picture state. An impossible state proposal is kept with LOW confidence and a
  flag: never a silent jump, never a silent drop. Keep the state graph free of cheap hub shortcuts.
- Let the model own the air picture through prompt rules, not more if-else code. Add or delete a code correction only
  after measuring (91 clips of 2026-12-01 from 11:30, `state-check`). Circuit side and descent-on-a-leg are prompt
  rules (code deleted in 0.0.28): do not re-add without a measurement. The sequencing correction stays.
- The pre-schema `*.picture.jsonl` files (`data/log/legacy/`) are not read; rebuild a day with `replay --fresh`.
- Replay: the simulated clock must never run while a clip is analysed (`_play_one` freezes it; the user's pause is
  separate, `_user_paused`).
- `analyze-log` asks before more than 20 paid LLM calls (`--yes` skips). `run` is the only capture command.
- UI: map + one side panel (aircraft states on top, radio conversation below, oldest first). No tabs, no emoji, SVG
  icons, amber = active only. Keep `width:max-content` + `flex:none` on marker content (Leaflet's 12px box).
  Leaflet and fonts are bundled. `/audio` serves only `.wav` (raw IQ stays private); `POST /api/replay` takes a
  validated JSON body only. Headless check: `Google Chrome --headless=new --screenshot=out.png
  --window-size=1500,920 --virtual-time-budget=15000 URL`.

## Facts from the user

- Callsigns: 3 phonetic letters, mostly starting with C, also D and B (helicopters), less often A, O, H; often
  shortened to the last 2. A call ending with the callsign is mostly the pilot. Tower wind goes with takeoff/landing
  clearances. Runways spoken 1-0 / 2-8. Encoded in `phonetic.py`, the speech prompt and `prompt.system`.
- Default models: `TRANSCRIBE_MODEL` gpt-4o-transcribe (shuts down 2027-02-26; `gpt-transcribe` needs `languages`,
  `keywords`, a context-style prompt), `EXTRACT_MODEL` gpt-5.4. The user sets `.env` themselves.
- LLHZ facts: `docs/llhz-reference.md`; points: `data/reference/llhz_points.json`.
