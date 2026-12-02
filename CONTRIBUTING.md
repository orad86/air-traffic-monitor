# Contributing

Thanks for helping. This page covers the workflow, the tests and the style rules. The README explains what the
project does; [docs/design](docs/design) explains why each part works the way it does.

## Workflow

1. Open an issue that describes the change.
2. Branch off `main` (`fix/<issue>-<slug>`, `feat/...`, `chore/...`). Never commit to `main` directly.
3. Bump the patch version in `pyproject.toml` (the only place the version lives; `air_traffic_monitor.__version__` reads it),
   then run `uv lock` so the lockfile records it (CI runs `uv sync --locked`).
4. Update the docs the change touches: README, `docs/design/*`, `CLAUDE.md`.
5. Commit with a message that references the issue, and open a pull request with `Closes #N`.
6. CI must pass: `ruff check`, `ruff format --check`, `pytest`.

Never commit `.env` or anything else with secrets. Runtime data (`data/audio`, `data/log`) is git-ignored.

## Tests

```sh
uv run pytest                       # all tests; no network, no radio, no .env
uv run pytest tests/test_aircraft.py -q
```

- **Isolation.** `tests/conftest.py` loads the frozen `tests/config.toml` (so retuning `config.toml` does not break
  tests), clears the model and key environment variables, stops writes to the real usage log, and keeps the CLI from
  loading `.env`.
- **Fakes.** Shared helpers live in `tests/fakes.py`: `FakeChat` (a schema-strict fake of the analysis LLM),
  `FakeAudio` (a fake speech-to-text client), signal generators and row builders. Test files import from
  `tests/fakes.py`, never from each other. `FakeChat` rejects keys the strict schema does not allow, so a fake answer
  cannot drift from what the real model may return.
- **Golden session.** `tests/test_golden.py` runs a whole scripted Tracker session (prompts, records, snapshots) and
  compares it with `tests/golden/session.json`. A refactor must leave it unchanged. An intended behaviour change regenerates it
  with `UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py`, and the pull request explains the diff.
- **Speech prompt.** `tests/test_stt_prompt.py` pins the transcription prompt byte for byte. Change the prompt only
  after `eval` on labelled clips shows a gain.
- **Config.** `tests/test_config.py` checks that `config.toml` and `tests/config.toml` have the same keys.
- One test file per module (`test_<module>.py`). Name a test after the behaviour it checks
  (`test_a_newer_sighting_contradicting_the_words_hides_their_position`).

## Measuring before changing

Some behaviour depends on noisy audio or on an LLM, and cannot be judged by reading a few outputs:

- **Speech-to-text or demodulator**: label clips (`label`), then compare variants with `eval` / `eval --demod`.
- **Analysis prompt or model**: replay the reference set (91 clips of 2026-12-01 from 11:30, `replay --fresh`) and
  compare `state-check` and the counts in [docs/experiments.md](docs/experiments.md). This costs API calls.

Approaches that were measured and removed are listed in [docs/experiments.md](docs/experiments.md). Do not bring one
back without a new measurement.

## Style

- `uv run ruff format` and `uv run ruff check` (120 columns, enforced in CI).
- **One source of tunables.** Every tunable is a key in `config.toml`; code reads `cfg["section"]["key"]`, never
  `.get(key, default)`. A new key goes into both `config.toml` and `tests/config.toml`.
- **Names say what they hold**: `plane`, `callsign`, `sighting`, `update`, `record`. One-letter names only in
  comprehensions, counters and DSP math. Named constants instead of magic numbers.
- **Every public function has a docstring** that says what it returns or does, and why when that is not obvious.
- **Keep the cores pure.** The squelch, the aircraft state machine, the schema checks, `resolve` and `view` take data
  and return data, so they are tested without I/O. Only `storage.py` reads and writes JSONL.
- **Prefer prompt rules to code corrections** for the analysis model; code checks physics and evidence. A new
  correction needs a measurement that shows the model fails the rule.
- Dashboard: one file (`web/static/index.html`, vanilla JS). Amber marks only what is active; no emoji; SVG icons.
