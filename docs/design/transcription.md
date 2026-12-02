# Capture and transcription

From radio samples to text: what each step does, and the measurements that set it up this way.

## Demodulator and squelch

Audio comes from our own AM demodulator ([iq.py](../../src/air_traffic_monitor/iq.py)):

1. raw samples from `rtl_sdr`;
2. shift from the tuning offset to 0 Hz;
3. 6.5 kHz channel filter;
4. envelope divided by the carrier level (AGC);
5. 250-3400 Hz voice band;
6. resample to 16 kHz.

**Tuner gain.** Keep `[radio] gain = 0` (tuner auto gain). On this dongle, fixed gains of 20-40 gave a raw level
about 14 dB lower than auto, so signals disappeared into the converter noise.

**Offset tuning** (`[radio] tune_offset_hz = 40000`). The dongle is tuned 40 kHz below 125.6 MHz and the channel is
shifted down digitally. The RTL-SDR has a DC spike and a raised noise floor at 0 Hz, exactly where the carrier sat
when tuned straight on. An idle probe (Dec 2026) showed the band around +40 kHz about 2.6 dB quieter and free of the
spike. That same-capture comparison is the only like-for-like number.

**Squelch** ([squelch.py](../../src/air_traffic_monitor/squelch.py), `[squelch]`). It works on RF channel power, not on the
audio. It opens when the level is `open_db` above a rolling noise floor, keeps `preroll_s` of audio from before, stays
open `hang_s` after the signal drops, keeps `tail_s` after the last voiced block, and discards clips shorter than
`min_duration_s`. The hang is short so a tower call and the pilot's readback stay separate clips when they can.

## Raw IQ per clip

With `[storage] save_iq = true` each clip also keeps the radio samples it was demodulated from:

- `HHMMSS.cu8`: interleaved uint8 I/Q at `iq_rate`, the same span as the WAV, pre-roll included. It opens in
  inspectrum or SDR++.
- `HHMMSS.cu8.json`: target and tuned frequency, offset, gain, ppm, rate, version.

That is about 0.5 MB per second of audio, about 10x the WAV. IQ older than `iq_keep_days` is deleted when capture
starts, except for labelled clips. The log row gets `iq` and `rf`:

- `carrier_offset_hz` / `ppm_suggest`: where the tower's carrier really is. `iq-info` prints the median
  `ppm_suggest` over clips with a clear carrier; set `[radio] ppm` to it. Sign: a carrier seen at +df Hz means
  ppm += -df / f_MHz.
- `carrier_db`: carrier above the channel noise. `mod_depth_rms`: how strongly the voice modulates the carrier (low
  means quiet, noisy speech after the AGC).
- `adc_rms_lsb` / `adc_clip_pct`: how much of the 8-bit ADC is used. A few LSB means weak and limited by
  quantisation. Any clipping means overload: lower the gain.

Why keep it: a bad transcript can come from the signal (weak, overmodulated, off frequency) or from our DSP, and the
WAV alone cannot tell which. With the IQ, `redemod` runs the demodulator again on old clips with other settings
(`--afc` centres the carrier exactly; `--detector sync` uses synchronous detection, which holds up better on weak
signals; channel width, voice band, AGC speed), and `eval --demod` compares those variants by word error rate on
labelled clips that have IQ. Change the live demodulator only after that comparison.

## Every call of a clip is transcribed

The squelch often stays open through pauses (tower and pilot in one clip, with 3-8 s of silence inside).
`gpt-4o-transcribe` then transcribes only **one** of the calls in the file: sometimes the first, sometimes the last,
different on every run. The same unchanged file gave 9, 40, 42 and 57 words.

So `transcribe.transcribe_clip`:

1. cuts the clip in the middle of every pause of at least `split_gap_s` (`audio.split_calls`). Nothing is trimmed,
   short readbacks are kept (a readback under 0.5 s is a real call), and only noise-only pieces are skipped;
2. transcribes each call in its own request, in parallel;
3. retries a call that comes back empty or one word long (`piece_retries`);
4. joins the texts, one call per line.

The log row keeps each call (`pieces`: start, text, attempts) and `incomplete`, the number of calls still empty after
the retries, so a possible miss is visible. On the clips that were being cut, two runs now agree (17/17 words
instead of 10, and 12/12 instead of 8 to 22).

**Choosing the gap.** On the 9 labelled clips, mostly single calls, word error and callsigns found are within noise
for 0.6 / 0.4 / 0.3 s. A 0.2 s gap is harmful: one pass scored 267% word error from invented text. 0.6 s misses
calls that follow each other quickly. The labels cannot yet measure completeness of multi-call clips: label some
long multi-call clips, then run `eval` (variants `current` and `calls-0.6s`).

**Invented calls from tiny pieces.** A piece with almost no speech (0.1-0.4 s: a click, a breath) comes back as a
whole, well-formed call: "Charlie Golf Mike, make left circuit" from 0.15 s. The model echoes the prompt's alphabet,
and those invented callsigns used to be snapped onto real aircraft. Real radio speech stays under about 6 words per
second, so a piece with more than `1 + max_words_per_s x speech_s` words is retried and then dropped
(`transcribe.plausible`); the row keeps it as `rejected`. The check is not applied to single-piece clips, whose speech
estimate is unreliable. On the 2026-12-01 11:30 clips it rejects 16 of 124 pieces, nearly all of them invented.

**Limits.** This cannot guarantee that nothing is missed: the model can still drop words inside a call, and weak
audio stays weak. Never trust a single whole-clip run for a multi-call clip.

## The speech prompt

The transcription prompt ([transcribe.py](../../src/air_traffic_monitor/transcribe.py)) holds **vocabulary and conventions
only**, never sample calls: on weak audio the models echo whatever the prompt says. It contains:

- the NATO alphabet as spelled in Hebrew, generated from `phonetic.LETTER_WORD` in a fixed order;
- the reporting point names, generated from `data/reference/llhz_points.json`;
- the conventions: callsigns are three phonetic letters, mostly starting with Charlie, also Delta or Bravo
  (helicopters), rarely Alfa, Oscar, Hotel, often shortened to the last two; runways spoken "1-0" / "2-8".

`tests/test_stt_prompt.py` pins the prompt byte for byte. Change it only after `eval` on labelled clips.

On 8 hand-picked clips the domain prompt made repeated transcriptions agree on the callsign, and without it the same
model scores 95-100% word error instead of about 70%. The prompt can bias the model toward "Charlie": confirm with
`label` + `eval`.

Other domain knowledge used after transcription:

- [phonetic.py](../../src/air_traffic_monitor/phonetic.py): finds phonetic runs (fuzzy), maps two-letter short forms to known
  aircraft, notes whether the callsign is at the start of the call (usually the tower) or the end (usually the
  pilot), and checks that a callsign is supported by the words.
- [waypoints.py](../../src/air_traffic_monitor/waypoints.py), [hebrew_numbers.py](../../src/air_traffic_monitor/hebrew_numbers.py):
  reporting points (with Hebrew prefixes such as מבצרה; "בצהריים" is flagged as a likely mis-hearing of Bazra) and
  altitudes in feet. They fill a blank position or altitude when exactly one is spelled out.

## Models

Measured choices (details in [experiments.md](../experiments.md#transcription-models-nov-2026)):

- `gpt-4o-transcribe` with the domain prompt is used (`TRANSCRIBE_MODEL`).
- `gpt-transcribe` (Jul 2026) needs another API shape: `languages=[...]` instead of `language`, optional
  `keywords=[...]`, and a context-style prompt in Hebrew. `evaluate.run_variant` supports these. With them it is
  still worse on this audio.
- Audio slow-down, noise reduction, band-pass filtering and loudness normalisation did not help (slow-down hurt
  badly). Local Whisper models were much worse.

**Deadline:** OpenAI documents that `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` and `whisper-1` shut down on
**26 Feb 2027**, so `gpt-transcribe` or a successor has to be adopted before then. Run `eval` on it periodically.
