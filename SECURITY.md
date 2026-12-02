# Security

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private reporting instead:
**Security -> Report a vulnerability** on this repository. Expect a first answer within a few days.

## Scope and assumptions

Air Traffic Monitor is a local, single-user tool. It is meant to run on your own machine next to an RTL-SDR dongle.

- The dashboard has **no authentication** and binds to `127.0.0.1` by default. Do not pass `--host 0.0.0.0` on a network
  you do not trust: anyone who can reach the port can read the air picture and the recorded audio.
- `/audio` serves only `.wav` files under `data/audio`; raw IQ stays private. `POST /api/replay` accepts only a
  validated JSON body.
- Recordings and transcripts are sent to the OpenAI API for speech-to-text and analysis. Do not run the tool where
  that is not acceptable.
- Your API key lives in `.env`, which is git-ignored. Never commit it or paste it into an issue.

## Not for navigation

This project is a hobby tool built from a public radio channel. It is not an air traffic service and must never be
used for navigation, separation or any safety decision.
