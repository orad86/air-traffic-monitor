# Air Traffic Monitor

[![CI](https://github.com/orad86/air-traffic-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/orad86/air-traffic-monitor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

A live air picture of Herzliya airport (LLHZ, Israel) built only from its radio frequency.

An RTL-SDR dongle listens to 125.6 MHz and records every transmission. Each one is transcribed (Hebrew with English
callsigns), and an LLM works out who said what to whom and where each aircraft is in the circuit. The result is a
map in the browser. Between calls the same dongle samples transponder traffic on 1090 MHz, which confirms callsigns,
altitudes and air/ground.

Status: a working prototype, used daily on one dongle. Open source under the MIT license; issues and pull requests
are welcome ([CONTRIBUTING.md](CONTRIBUTING.md)).

> **Not for navigation.** A hobby tool built from a public radio channel, not an air traffic service. Never use it
> for separation or any safety decision. Receiving is legal in most countries, but check your local rules.

![The dashboard during a replay: map with the runway, circuit, reporting points and aircraft with uncertainty rings;
side panel with one line per aircraft and the radio conversation](docs/images/dashboard.jpg)

*A replay of 2026-12-01: runway 28 in use, CSN number one on final, CDJ number two on base with a landing clearance,
CDK rolling out, DAV inbound at Bazra. Each radio message shows the state change it caused.*

## What you need

- An RTL-SDR dongle (tested: RTL2832U + R820T) and an antenna for the airband. A plain whip extended to about
  58-61 cm (a quarter wave at 122 MHz), vertical, near a window, works. The same whip also hears nearby aircraft
  on 1090 MHz.
- macOS on Apple Silicon (tested). Linux should work with the same tools.
- An OpenAI API key, for speech-to-text and the analysis.
- [uv](https://docs.astral.sh/uv/) for Python.

## Quickstart

```sh
brew install librtlsdr        # rtl_sdr, rtl_test
brew install dump1090-fa      # optional: transponder traffic on 1090 MHz
rtl_test -t                   # should list the dongle
uv sync
cp .env.example .env          # set OPENAI_API_KEY (and optionally the model names)
uv run air-traffic-monitor calibrate # live level and noise floor: wait for a transmission and watch it jump
uv run air-traffic-monitor run       # listen, transcribe, analyse; dashboard at http://127.0.0.1:8000
```

Settings live in [config.toml](config.toml) (see [Configuration](#configuration)). Use `[radio] ppm` to correct
the dongle's frequency error (`rtl_test -p`, or `iq-info` once you have clips).

## How it works

```mermaid
flowchart LR
    dongle[RTL-SDR dongle] -->|raw IQ, rtl_sdr| demod[AM demodulator<br/>iq.py]
    demod --> squelch[Adaptive squelch<br/>squelch.py]
    squelch -->|one clip per transmission| log[WAV + raw IQ + log row<br/>log.py]
    log --> stt[Speech-to-text, one request per call<br/>transcribe.py]
    stt --> tracker[Tracker: one LLM call per clip,<br/>checked by code<br/>picture.py]
    tracker --> web[Dashboard<br/>web/]
    dongle -.->|quiet moments: 1090 MHz burst,<br/>dump1090-fa| xpdr[Transponder traffic<br/>transponder.py]
    xpdr -.-> tracker
```

1. **Capture** (`radio.py`, `iq.py`, `squelch.py`, `capture.py`). `rtl_sdr` streams raw IQ, tuned 40 kHz below the
   channel to keep the carrier off the dongle's DC spike. Our own AM demodulator turns it into 16 kHz audio. A
   squelch on RF power cuts out each transmission.
2. **Log** (`log.py`, `storage.py`). Each transmission becomes a WAV, its raw IQ (for later diagnosis) and one log row.
3. **Transcribe** (`transcribe.py`, `audio.py`). One clip often holds several calls, so it is cut at every pause and
   each call is transcribed on its own. The prompt holds only the vocabulary.
4. **Analyse** (`picture.py`, `prompt.py`, `resolve.py`, `schema.py`). One LLM call per clip splits it into
   transmissions and messages, names the aircraft each message concerns, and proposes a state for each aircraft
   (holding, downwind, final, ...). Code then checks the answer: the words must be reproduced exactly, a callsign
   must be supported by the words, and the state change must be possible.
5. **Aircraft state** (`aircraft.py`, `view.py`). A state machine with minimum times per transition. Impossible
   proposals are kept but flagged with low confidence. States age on the map when nobody is heard.
6. **Transponder** (`transponder.py`). While the frequency is quiet, the dongle spends a few seconds on 1090 MHz.
   The traffic confirms callsigns and gives altitude and air/ground. It never gates what was said.
7. **Dashboard** (`web/`). A map with the runway, circuit and reporting points, one line per aircraft with its
   state, and the radio conversation with the state change each message caused.

Design notes with the reasons and measurements behind each part:
[transcription](docs/design/transcription.md), [transcript schema](docs/design/transcript-schema.md),
[aircraft state](docs/design/aircraft-state.md), [transponder](docs/design/transponder.md).
What was tried and removed: [docs/experiments.md](docs/experiments.md).

## Commands

| Command | What it does |
|---|---|
| `run` | Everything: record, transcribe, analyse, dashboard. `--no-web`, `--no-analyse` (needs `--no-web`), `--no-transcribe` (only record), `--seconds N`, `--host`, `--port` |
| `serve` | Dashboard only, showing what is already analysed |
| `replay` | Play recorded traffic on the dashboard with a simulated clock. `--speed` (10), `--idle-cap` (4 s), `--day`, `--from HH:MM`, `--until HH:MM`, `--fresh` (re-analyse with the LLM), `--retranscribe` (transcribe again, then analyse) |
| `calibrate` | Live level, noise floor and headroom |
| `transcribe FILE.wav` | Transcribe one file the way the live path does (nothing is logged) |
| `transcribe-log` | Transcribe captured clips that have no transcript yet |
| `analyze-log` | Analyse transcripts not analysed yet; asks before more than 20 LLM calls (`--yes` skips) |
| `state-check` | Replay stored analyses and list impossible state transitions (`--day`) |
| `label` | Listen to clips and type what was said (builds `data/eval/labels.jsonl`) |
| `eval` | Score transcription variants on the labels (word error rate, callsigns found); `--demod` scores demodulator variants from saved IQ, `--xpdr` with vs without transponder hints |
| `iq-info [CLIP...]` | RF diagnostics of saved IQ: carrier offset, suggested ppm, carrier strength, ADC level |
| `redemod CLIP` | Demodulate a saved clip again with other settings (`--afc`, `--detector sync`, `--play`, `--transcribe`) |
| `xpdr-scan` | One burst on 1090 MHz: who is around (stop `run` first, one dongle) |
| `xpdr-db-update` | Refresh `data/reference/4x_aircraft.json` (hex address -> registration) |

All commands: `uv run air-traffic-monitor <command> --help`.

### Replay controls

The dashboard of a replay has restart, pause/play, next call and speed (1x to 30x). Keyboard: space = pause/play,
right arrow = next call. Restarting replays from a cache, so it costs no API calls. The same controls are
`POST /api/replay` with `{"action": "pause|play|toggle|next|restart|speed", "speed": n}`. A `--fresh` or
`--retranscribe` replay first analyses every clip (the page shows `PREPARING n / N`) and then plays. Nothing is
written to your real logs.

## Data files

Everything under `data/audio` and `data/log` is git-ignored. Days are UTC.

| File | One row per | Written by |
|---|---|---|
| `data/audio/DAY/HHMMSS.wav` | transmission: 16 kHz mono audio | `log.py` |
| `data/audio/DAY/HHMMSS.cu8` + `.cu8.json` | transmission: raw IQ and its tuning; deleted after `iq_keep_days` unless labelled | `log.py` |
| `data/log/DAY.jsonl` | captured clip: time, duration, levels, RF metrics | `log.py` |
| `data/log/DAY.tx.jsonl` | transcript: text, `pieces` (one per call), `incomplete`, `rejected` | `pipeline.py` |
| `data/log/DAY.transcript.jsonl` | analysed clip: transmissions -> messages -> aircraft, state updates | `picture.py` |
| `data/log/DAY.xpdr.jsonl` | transponder burst: the aircraft heard on 1090 MHz | `transponder.py` |
| `data/log/usage.jsonl` | paid API call (the dashboard shows today's count) | `transcribe.log_usage` |
| `data/log/legacy/` | old `*.picture.jsonl` analyses (before the transcript schema), kept but not read | - |
| `data/eval/labels.jsonl` | labelled clip: what was really said | `evaluate.py` |

The air picture is rebuilt from the `*.transcript.jsonl` files on start, with no LLM calls. To rebuild an old day
with the current rules, use `replay --fresh`.

Committed reference data: `data/reference/llhz_points.json` (reporting points and coordinates) and
`data/reference/4x_aircraft.json` (registrations). Airport facts are in
[docs/llhz-reference.md](docs/llhz-reference.md), radio phraseology in
[docs/hebrew-rt-glossary.md](docs/hebrew-rt-glossary.md).

## Configuration

[config.toml](config.toml) is the only place for tunables, with a comment on each key. Its sections:

| Section | What it sets |
|---|---|
| `[radio]` | frequency (125.6 MHz), tuner gain (`0` = auto, best on this dongle), ppm, IQ rate, channel width, tuning offset |
| `[squelch]` | open threshold above the rolling noise floor, hang time, pre-roll, minimum and maximum clip length |
| `[storage]` | data folders, whether to keep raw IQ and for how long |
| `[transcribe]` | language, cutting clips into calls (`split_gap_s`), retries, the invented-call limit (`max_words_per_s`) |
| `[airport]` | name, time zone, runway geometry, circuit side and altitude (used for the map and the analysis prompt) |
| `[picture]` | how many recent transmissions and how many minutes of aircraft go into the analysis prompt |
| `[transponder]` | burst timing and gain (fixed 49.6: auto gain hears nothing at 1090 MHz), filters, how long a sighting counts |

Environment (`.env`, see [.env.example](.env.example)): `OPENAI_API_KEY`, `TRANSCRIBE_MODEL` (default
`gpt-4o-transcribe`), `EXTRACT_MODEL` (default `gpt-5.4`), and `SDR_CONFIG` to use another config file.

The tower frequency on the charts is 122.20; this project listens on 125.6 because that is where Herzliya traffic
was heard. Runway 10/28 was 11/29 before 2023; old numbers are accepted.

## Limits

- Transcription of weak AM audio is the main limit. The same clip can give different text on two runs. Measure
  changes with `label` and `eval`, not by eye.
- Positions come from what is said (circuit leg, reporting point), so they are approximate and drawn with an
  uncertainty ring. Only ADS-B aircraft have an exact position; most local aircraft send Mode S without one.
- `gpt-4o-transcribe` shuts down on 26 Feb 2027 and its successor `gpt-transcribe` scored worse on this audio so
  far (see [docs/design/transcription.md](docs/design/transcription.md)).

## Development

```sh
uv sync                        # includes the dev tools (ruff, pytest)
uv run pytest                  # all tests, a few seconds; no network, no radio, no .env
uv run ruff check              # lint
uv run ruff format             # format (120 columns)
UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py   # only after an intended behaviour change
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs `ruff check`, `ruff format --check` and `pytest` on
every pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow, the test layout and the style rules.

## Privacy and security

The dashboard has no login and listens on `127.0.0.1` only; keep it that way unless you trust the network. Clips and
transcripts are sent to the OpenAI API. Details and how to report a problem: [SECURITY.md](SECURITY.md).

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md). Changes to transcription, the prompt or the demodulator need an `eval`
result on labelled clips. [docs/experiments.md](docs/experiments.md) lists what was already tried.

## License

[MIT](LICENSE).
