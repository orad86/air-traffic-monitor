# sdr-aviation

Experiments with an RTL-SDR dongle for aviation: monitor LLHZ (Herzliya) 125.6 MHz, record each transmission, transcribe it (Hebrew + English callsigns), and show reported aircraft positions on a live map.

Status: setup, `calibrate`, `capture` and transcription done. Dashboard is tracked in issue #4.

## Install (macOS, Apple Silicon)

```sh
brew install librtlsdr        # provides rtl_fm, rtl_test
rtl_test -t                   # should list the RTL2832U / R820T
uv sync
cp .env.example .env          # add OPENAI_API_KEY (needed from step 3)
```

## Use

```sh
uv run sdr-aviation calibrate            # live level / noise floor; wait for or key a transmission
uv run sdr-aviation capture             # save every transmission (Ctrl-C to stop; --seconds N to limit)
uv run sdr-aviation transcribe-log      # transcribe captured clips that have no transcript yet
uv run sdr-aviation transcribe FILE.wav  # transcribe one file (not logged)
uv run pytest
```

`capture` transcribes each transmission as it arrives (`--no-transcribe` to disable). Transcripts are appended to `data/log/YYYY-MM-DD.tx.jsonl` (`id`, `ts_utc`, `ts_local`, `duration_s`, `audio`, `text`); API calls are recorded in `data/log/usage.jsonl`. Needs `OPENAI_API_KEY` in `.env`; models come from `TRANSCRIBE_MODEL` (default `gpt-4o-transcribe`). Transcription is Hebrew (`language = "he"`) with an aviation prompt; accuracy on noisy radio audio is mixed and results can vary between runs.

### Capture output

Each transmission becomes `data/audio/YYYY-MM-DD/HHMMSS.wav` (UTC, 16 kHz mono) plus one line in `data/log/YYYY-MM-DD.jsonl` with `ts_utc`, `ts_local`, `duration_s`, `peak_db`, `avg_db`, `floor_db` and the audio path. Both folders are git-ignored.

The squelch is adaptive: it opens when the level is `open_db` above a rolling noise floor, keeps 0.5 s of pre-roll, stays open `hang_s` after the signal drops, and discards clips shorter than `min_duration_s`. Tune these in `[squelch]` in config.toml. Keep `gain = 0` (tuner auto gain): on this dongle fixed gains of 20–40 gave a raw level about 14 dB lower than auto, so signals disappear into the converter noise.

Settings live in [config.toml](config.toml): frequency, tuner gain, PPM correction, squelch thresholds.

## Antenna tips

Extend each whip element to about 58–61 cm (quarter wave at 122 MHz), vertical, near a window. Find PPM error with `rtl_test -p` and set `ppm` in config.toml.
