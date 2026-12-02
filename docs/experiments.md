# Experiments and measurements

The measurements behind the current choices, and the approaches that were measured and removed, so the same ideas
are not retried without new evidence. Numbers are from the dates given; removed code paths no longer exist.

## Transcription models (Nov 2026)

7 labelled clips, mean word error; noise about +-5-8 points.

| Model | Error | Notes |
|---|---|---|
| `gpt-4o-transcribe` + domain prompt (**used**) | ~70-73% | first call of a clip usually right, later calls often lost (fixed since by cutting clips into calls) |
| `gpt-transcribe` (Jul 2026) | 92-96% | needs `languages=[...]`, optional `keywords`, and a context-style prompt in Hebrew (the old `language` + task-style prompt gave empty text). Found 2 of 9 callsigns vs 4 of 9, though it captures more of long multi-call clips |
| `gpt-4o-mini-transcribe` (also the 2025-12-15 version) | 340-400% | repeats the prompt back on weak audio |
| `gpt-4o-transcribe-diarize` | not scored | no prompt allowed, guessed English without a language hint |
| `gpt-audio-1.5` (audio chat model, long instruction) | 94-224% | best structure on multi-call clips but often refuses, returns nothing or invents words |
| local ivrit.ai Whisper turbo | much worse | frequent "תודה רבה" hallucinations (see below) |

Without the domain prompt the same model scores 95-100%. `uv run air-traffic-monitor eval` reproduces the comparison.

## Analysis model and prompt (Dec 2026)

The reference set: the 91 clips of 2026-12-01 from 11:30, analysed on a fresh Tracker, one run each.

**Model** (before 0.0.28, with the code corrections on):

| | gpt-5.4-mini | gpt-5.4 | gpt-6.2-sol |
|---|---|---|---|
| impossible state changes | 7 | **3** | 6 |
| "number two" read as a position | 4 | **0** | 1 |
| circuit side invented | 13 | **0** | 0 |
| clearance does not fit the state | 2 | **2** | 9 |

gpt-5.4 is the best of the three for the air picture, at about 3 cents per clip (about 6k tokens), and is the
default since 0.0.28.

**Prompt rules instead of code** (0.0.28, issue #56, gpt-5.4): the analysis prompt was rewritten in titled sections
with the airport facts from `config.toml`, and two rules moved from code into it.

| | old prompt + corrections | new prompt, no corrections |
|---|---|---|
| impossible transitions (`state-check` / as applied) | 4 / 3 | **3 / 2** |
| circuit sides proposed (not said, wrong for the runway) | 44 (43 not said) | **3 (all said, 0 wrong unsaid)** |
| descent-on-a-leg correction needed | 0 | **0** |
| "number N, traffic ahead on <leg>" read as the aircraft's own leg | 0 | 2 |
| clearance does not fit the state | 7 | 6 |
| word-check fallbacks | 0 | 0 |

**First state-machine run** (91 clips 09:23-09:55 UTC, `gpt-5.4-mini`): 89 passed the word check (2 fell back), 51
state proposals gave 46 state changes, 3 impossible (6.5%, against 22% impossible changes with the old per-message
facts over a whole day; not exactly comparable). The model proposed `unknown` in 9 of 46 when it could not decide.

**Transponder confirms instead of gating** (issue #41, same clips, full pipeline): exact callsign matches 17 -> 49,
messages with no aircraft 72 -> 40, snaps to another aircraft 20 -> 7.

## Local (offline) backends (removed in 0.0.25)

Both models used to be able to run locally (whisper.cpp and llama.cpp servers). The code was removed because neither came close to the cloud models on this audio; this is what was measured, in case it is worth trying again with newer models.

```sh
brew install whisper-cpp llama.cpp
# weights go in models/ (git-ignored):
#  models/whisper/ivrit-large-v3-turbo.bin  <- huggingface.co/ivrit-ai/whisper-large-v3-turbo-ggml (ggml-model.bin)
#  models/llm/Qwen3-4B-Q4_K_M.gguf          <- huggingface.co/Qwen/Qwen3-4B-GGUF
```

Measured on an M4 (Nov 2026), on ~80 real transmissions: the Hebrew Whisper turbo runs at ~0.2x real time but its text is much worse than the cloud on this noisy AM audio (frequent "תודה רבה" hallucinations, missed callsigns), so **transcription stays on the cloud by default**. Qwen3-4B with schema-constrained JSON returns valid output every time (~7 s per call) and rarely invents a runway, but agrees with the cloud analysis on speaker only ~50% and callsign ~17% (the cloud is not ground truth). Qwen3-1.7B without constrained JSON was unusable. Installing llama.cpp upgrades the shared `ggml` library; if `whisper-server` then fails with a missing `libggml` error, run `brew reinstall whisper-cpp`.

## Audio ideas tried, and the correction step (Nov 2026, 7 labelled clips; removed in 0.0.25)

Cleaning up the audio before transcription did **not** help: slowing it to 80% speed (pitch-preserving) cut callsigns found from 44% to 11%, 65% speed to 30%; spectral-gating noise reduction was neutral (37% vs 44%, within noise); band-pass filtering and loudness normalisation were neutral or worse. The models were trained on natural-speed speech.

What did help somewhat is an **intermediate correction step** (`correct.py`, removed), following research on LLM error correction with hypotheses from two different speech systems and on biasing toward expected callsigns. For each recording it collects four transcriptions (gpt-4o-transcribe twice, gpt-transcribe, and gpt-4o-transcribe on noise-reduced audio), then an LLM fuses them given the glossary, the callsigns active on the frequency and the last calls, under strict "never invent" rules:

| | callsigns found | invented callsigns | word error |
|---|---|---|---|
| single transcription (today's default) | 56% (15/27) | 37% (7/19) | 75% |
| fusion, 4 hypotheses + active callsigns, `gpt-5.4` | **78% (21/27)** | **22% (5/23)** | 71% |
| fusion with `gpt-5.4-mini` | 56-63% | 50-56% | 86-93% |

The stronger model matters (the mini one invents text). The evidence is modest (7 clips, 27 callsigns), and it cost about 6 API calls per call, so it stayed off and was removed in 0.0.25 (the per-call splitting in `transcribe_clip` fixed the larger problem of lost calls). To try it again, restore `correct.py` from git history (removed in issue #50) and measure with `eval`.

## Model corrections in code (removed in 0.0.28, issue #56)

Two corrections of the analysis model's state proposals were deleted after a paid measurement: the 91 clips of
2026-12-01 from 11:30, analysed on a fresh Tracker with gpt-5.4, once with the old prompt and the corrections on and
once with the rewritten prompt and the corrections off (counted, not applied).

- **Circuit side only when said** (`aircraft.side_said`): the old prompt let the model fill `circuit_side`, and it did
  in 44 updates (43 not said; with gpt-5.4-mini one had flipped CSN's downwind south of the runway). With the new
  prompt rule it proposed 3, all said in the words ("שמאל", "פנה ימינה", "הפנייה הימינה"); the regex would have dropped
  the two "ימינה" ones. Deleted.
- **A descent on a circuit leg keeps the leg** (`Tracker._apply_state`): needed 0 times in either run (now a prompt
  rule). Deleted.
- **Sequenced behind traffic** (`aircraft.sequenced_behind` / `behind`): still needed twice (CDK put on final behind
  traffic on base, DAV on base behind traffic at the end of downwind). Kept.

Impossible transitions: 4 (`state-check`) / 3 (as applied) before, 3 / 2 after.
