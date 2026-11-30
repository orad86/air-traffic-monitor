# sdr-aviation

Experiments with an RTL-SDR dongle for aviation: monitor LLHZ (Herzliya) 122.2 MHz, record each transmission, transcribe it (Hebrew + English callsigns), and show reported aircraft positions on a live map.

Status: setup + `calibrate` done. Capture, transcription and dashboard are tracked in issues #2–#4.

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
uv run pytest
```

Settings live in [config.toml](config.toml): frequency, tuner gain, PPM correction, squelch thresholds.

## Antenna tips

Extend each whip element to about 58–61 cm (quarter wave at 122 MHz), vertical, near a window. Find PPM error with `rtl_test -p` and set `ppm` in config.toml.
