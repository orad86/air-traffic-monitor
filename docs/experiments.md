# Experiments that were measured and removed

Kept so the same ideas are not retried without new evidence. Numbers are from the dates given; the code paths no longer exist.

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
