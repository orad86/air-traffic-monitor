# sdr-aviation

Experiments with an RTL-SDR dongle for aviation: monitor LLHZ (Herzliya) 125.6 MHz, record each transmission, transcribe it (Hebrew + English callsigns), and show reported aircraft positions on a live map.

Status: setup, capture, transcription and the live air-picture dashboard are done.

## Install (macOS, Apple Silicon)

```sh
brew install librtlsdr        # provides rtl_fm, rtl_test
brew install dump1090-fa      # transponder traffic on 1090 MHz (optional, see below)
rtl_test -t                   # should list the RTL2832U / R820T
uv sync
cp .env.example .env          # add OPENAI_API_KEY (needed from step 3)
```

## Use

```sh
uv run sdr-aviation calibrate            # live level / noise floor; wait for or key a transmission
uv run sdr-aviation run                 # everything: listen -> transcribe -> air picture -> dashboard at http://127.0.0.1:8000
uv run sdr-aviation replay              # play the recorded traffic from the beginning on the dashboard (simulated clock)
uv run sdr-aviation serve               # dashboard only (shows what is already logged)
uv run sdr-aviation analyze-log         # build the picture from transcripts not yet analysed
uv run sdr-aviation capture             # save every transmission (Ctrl-C to stop; --seconds N to limit)
uv run sdr-aviation transcribe-log      # transcribe captured clips that have no transcript yet
uv run sdr-aviation transcribe FILE.wav  # transcribe one file (not logged)
uv run sdr-aviation label               # listen to clips and type what was said (builds data/eval/labels.jsonl)
uv run sdr-aviation eval                # score transcription variants on your labels (word error rate)
uv run sdr-aviation eval --demod        # score demodulator variants, re-demodulated from saved IQ
uv run sdr-aviation eval --xpdr         # with vs without transponder traffic, on labelled clips that have traffic logged
uv run sdr-aviation xpdr-scan           # one burst on 1090 MHz: who is around (stop run/capture first: one dongle)
uv run sdr-aviation xpdr-db-update      # refresh data/reference/4x_aircraft.json (hex -> registration)
uv run sdr-aviation iq-info [CLIP...]   # RF diagnostics of saved IQ (carrier offset, suggested ppm, ADC level)
uv run sdr-aviation redemod CLIP --afc --detector sync --play   # demodulate a saved clip again, compare by ear
uv run pytest                           # tests (isolated: frozen tests/config.toml, no network)
uv run ruff check && uv run ruff format # lint and format (CI runs both, plus pytest)
```

`capture` transcribes each transmission as it arrives (`--no-transcribe` to disable). Transcripts are appended to `data/log/YYYY-MM-DD.tx.jsonl` (`id`, `ts_utc`, `ts_local`, `duration_s`, `audio`, `text`); API calls are recorded in `data/log/usage.jsonl` (the dashboard shows today's count). Needs `OPENAI_API_KEY` in `.env`; models come from `TRANSCRIBE_MODEL` (default `gpt-4o-transcribe`). Transcription is Hebrew (`language = "he"`) with an aviation prompt; accuracy on noisy radio audio is mixed and results can vary between runs.

### Capture output

Each transmission becomes `data/audio/YYYY-MM-DD/HHMMSS.wav` (UTC, 16 kHz mono) plus one line in `data/log/YYYY-MM-DD.jsonl` with `ts_utc`, `ts_local`, `duration_s`, `peak_db`, `avg_db`, `floor_db`, `audio_rms_db` / `audio_clip_pct` (level of the WAV we transcribe) and the audio path. Both folders are git-ignored.

### Raw IQ per clip (audio-quality debugging)

With `[storage] save_iq = true` (default) each clip also keeps the radio samples it was demodulated from: `HHMMSS.cu8` (interleaved uint8 I/Q at `iq_rate`, the same span as the WAV including pre-roll; opens in inspectrum or SDR++) and `HHMMSS.cu8.json` (target and tuned frequency, offset, gain, ppm, rate, version). That is about 0.5 MB per second of audio, ~10x the WAV; IQ older than `iq_keep_days` (14) is deleted on capture start, except for labelled clips. The log line gets `iq` and `rf`:

- `carrier_offset_hz` / `ppm_suggest`: where the tower's carrier really is. `iq-info` prints the median `ppm_suggest` over clips with a clear carrier; set `[radio] ppm` to it.
- `carrier_db`: carrier above the channel noise. `mod_depth_rms`: how strongly the voice modulates the carrier (low = quiet, noisy speech after the AGC).
- `adc_rms_lsb` / `adc_clip_pct`: how much of the 8-bit ADC is used. A few LSB means weak and quantisation-limited; any clipping means overload (lower the gain).

Why: a bad transcript can come from the signal (weak, overmodulated, off-frequency) or from our DSP; the WAV alone cannot tell. With the IQ, `redemod` re-runs the demodulator on old clips with other settings (`--afc` centres the carrier exactly, `--detector sync` uses synchronous detection which holds up better on weak signals, plus channel width, voice band, AGC speed), and `eval --demod` compares those variants by WER on labelled clips that have IQ (label new clips first; older ones have none). Change the live demodulator only after that comparison.

**Offset tuning** (`[radio] tune_offset_hz = 40000`): the dongle is tuned 40 kHz below 125.6 and the channel is shifted down digitally, because the RTL-SDR has a DC spike and a raised noise floor at 0 Hz, exactly where the carrier sat when tuned straight on. An idle probe (Dec 2026) showed the band around +40 kHz about 2.6 dB quieter and spike-free; that same-capture comparison is the only like-for-like number. (The squelch floor also read about -45 dBFS vs a median of -33.7 dBFS on the Nov 30 clips, but those were recorded at a different location, farther from the airport, with auto gain, so that difference says nothing about the offset.)

The squelch is adaptive: it opens when the level is `open_db` above a rolling noise floor, keeps 0.5 s of pre-roll, stays open `hang_s` after the signal drops, and discards clips shorter than `min_duration_s`. Tune these in `[squelch]` in config.toml. Audio comes from our own AM demodulator (`backend = "iq"`, [src/sdr_aviation/iq.py](src/sdr_aviation/iq.py)): raw samples from `rtl_sdr` -> shift from the tuning offset to 0 Hz -> 6.5 kHz channel filter -> envelope divided by the carrier level (AGC) -> 250-3400 Hz voice band -> 16 kHz. The squelch works on RF channel power, not on the audio. `backend = "rtl_fm"` selects the old path. Keep `gain = 0` (tuner auto gain): on this dongle fixed gains of 20–40 gave a raw level about 14 dB lower than auto, so signals disappear into the converter noise.

Settings live in [config.toml](config.toml): frequency, tuner gain, PPM correction, squelch thresholds.

## Antenna tips

Extend each whip element to about 58–61 cm (quarter wave at 122 MHz), vertical, near a window. The same whip, although off-resonance, hears nearby aircraft at 1090 MHz. Find PPM error with `rtl_test -p` and set `ppm` in config.toml.

## Air picture and dashboard

`run` sends every transcript, one at a time and in order, to an LLM (`EXTRACT_MODEL`, default `gpt-5.4-mini`) together with its **session memory**: the current state (active aircraft with phase/position/altitude/route, runway in use, wind, QNH, recent airport operations) and the last 12 transmissions. That is how it tells which call belongs to which aircraft, who a reply is for, and which runway is active. Aircraft not heard for 30 minutes drop out of the prompt; everything stays in the logs. Each analysed clip is appended to `data/log/YYYY-MM-DD.transcript.jsonl` (schema below), and the state is rebuilt from those files on restart (no LLM needed); the older `*.picture.jsonl` files (one flat record per clip) are still read.

The dashboard has a map (runway, reporting points, aircraft markers that fade after 5 min and disappear after 15), an **Aircraft** tab (a card and conversation thread per aircraft), a **Tower** tab (runway in use, wind, QNH, airport operations, tower calls) and **All transmissions**; every line has a play button. Positions come from what is *said* (circuit leg, runway, reporting point), so they are approximate: see [docs/llhz-reference.md](docs/llhz-reference.md) for the chart data used and `[airport]` in config.toml for the geometry.

**Frequency note:** the AIP charts list Herzliya TWR 122.20, CPT 121.70 and 129.40, not 125.6. This project listens on 125.6 because that is where Herzliya traffic was heard; what 125.6 is exactly is unverified.

## Transponder traffic (1090 MHz) as ground truth

The radio words are noisy, but the aircraft's own transponder is not. While the frequency is quiet, `run`/`capture` pause the voice stream, listen on **1090 MHz** for `dwell_s` (6 s, `dump1090-fa`), and resume: the one dongle is time-shared and a burst never starts while a call is open or hanging. Each burst is logged to `data/log/YYYY-MM-DD.xpdr.jsonl`; `transponder.traffic_at(ts)` returns who was heard in the 3 minutes before any moment, so live runs, replays and eval all see the same traffic.

What it gives: **callsign, altitude, climbing/level/descending, and the on-the-ground flag.** Most local GA has Mode S *without* ADS-B, so there is **no position** for them (only the few ADS-B aircraft get a map marker); aircraft whose transponder is off, or that no radar interrogates, do not appear at all. Hex addresses are mapped to registrations with `data/reference/4x_aircraft.json` (4X rows of the public tar1090-db: `xpdr-db-update`), because most replies carry no flight ID.

**The transponder confirms, it does not gate.** The bursts only *sample* the traffic (a few seconds a minute, and Mode S only answers when a radar interrogates): on 2026-12-01 an aircraft was seen in one burst out of three to five, CHP went 10 minutes unseen while talking and DAV called 8 times before its first sighting. Treating the roster as the complete list dropped 32 of 60 clearly spelled callsigns and moved 10 onto the wrong aircraft (CGB's landing clearance went to CGO). So:
- A **clearly spelled** callsign (three letters in the words, starting with C/D/B/A/O/H) is kept as it is, even when no burst has seen it yet: it is shown with "No transponder seen yet" (and UNCERTAIN while it was heard only once). It is never re-assigned to a known aircraft one letter away, not by the code and not by the model (the words "Charlie Delta Kilo" are CDK even if only CDJ was seen).
- Only a **garbled** callsign (a first letter no local registration has, or a two-letter short form) is snapped to the one known callsign it is close to, else dropped.
- A sighting keeps a callsign "known around" for `memory_s` (30 min); its altitude and air/ground status count only while it is `fresh_s` (5 min) old.
- The aircraft list holds everyone heard on the radio or seen by the transponder in the last `window_s` (15 min), merged. While bursts run, an aircraft heard only once and never seen by a transponder is listed but not drawn (it may be a mis-hearing), and an aircraft never seen by a transponder leaves the list once its state is unknown and nothing was heard for 5 minutes.
- Measured on the same clips with the full pipeline (fresh transcription + LLM): exact callsign matches 17 -> 49, messages with no aircraft 72 -> 40, snaps to another aircraft 20 -> 7; DAV 0 -> 7 messages, CGB 4 -> 9, CGO 5 -> 2 (CGB's clearances no longer land on it). Cost: a few callsigns misheard twice in a row (CAV for DAV, CVK) still show as unconfirmed aircraft.

How it is used: the traffic list goes to the correction step and to the analysis LLM ("a call one letter off CWC, which is climbing through 650 ft nearby, is probably CWC"; "a transponder at 900 ft is not taxiing"). Callsigns are also merged into the rule-based matcher, but a transponder callsign is only accepted when the transcript supports it (equal, short form, or one letter off): the transponder says who is around, the words still say who is calling. Measured altitude and ground state override a contradicting spoken guess; for ADS-B aircraft the real position replaces the guessed circuit position. The dashboard has a **Transponder** tab (aircraft also heard on the radio are marked) and grey outline markers for ADS-B contacts.

Measured on this dongle and the airband whip (Dec 2026): **tuner auto gain hears nothing at 1090 MHz, fixed 49.6 dB works**; 6 s bursts return 3-4 local aircraft with altitude (flight ID in about half of them); `rtl_adsb` decoded about 100x fewer frames than dump1090-fa, so dump1090-fa is used. `stt_hints = true` in `[transponder]` also names the nearby callsigns in the speech-to-text prompt; it is **off** because weak audio makes models echo what the prompt says. Turn it on only if `eval --xpdr` (callsigns found, WER) shows a gain on labelled clips captured with transponder bursts running; the older labels have no traffic and are skipped.

## Improving transcription

Transcripts from noisy radio audio are unreliable, and the same clip can give different text per model or prompt. Use `label` to type what was really said for ~20+ clips, then `eval` to compare variants (current, no prompt, auto language, filtered audio, mini model) by word error rate before changing defaults. Analyses the LLM marks `low` confidence are shown in the feed but do not change the aircraft or airport state.

### Transcript schema: transmissions and messages (Dec 2026)

A clip can hold several transmissions (tower, pilots, readbacks) and **one tower burst can address several aircraft** with a different instruction each ("CWC cleared to land 28, CSN number two, extend downwind"). A single record per clip with one callsign cannot represent that: the whole text ended up in one aircraft's thread. So the analysis returns, per clip (see [schema.py](src/sdr_aviation/schema.py)):

```
clip -> transmissions[]  one burst of one speaker: speaker, audio range, shared airport facts (runway in use, wind, QNH)
          -> messages[]  the part for specific aircraft: aircraft[{callsign, role sender|addressee|mentioned, heard, match}],
                         text, per-aircraft facts (phase, zone, altitude, runway, intent, ...)
```
- One text-only LLM call per clip (the speech pieces + the transponder roster + recent messages) splits the clip. Its answer must pass a **word check**: the message texts, in order, must contain exactly the words of the pieces (no word dropped between aircraft, none invented, none "corrected"). If it fails the call is repeated once, then every piece is kept as its own low-confidence message (`structure: "fallback"`: shown in the log, changes nothing in the picture). Callsign corrections go into `aircraft.callsign`, never into the text.
- Callsigns are checked per message: when the words spell a callsign, the aircraft assigned must be supported by them (equal, short form, letters in order, or one letter off), even if it is known: the model otherwise guesses from context (in one replay 29% of assignments went to an aircraft the words did not spell). A garbled callsign is snapped to the nearest known one (`match`: `exact`, `short_form`, `snapped`, `context` when the words name nobody, `none`).
- What was said never overrides the transponder: a zone or position from the words that contradicts it (said "holding point", transponder 2400 ft airborne) is not drawn. Aircraft that are on the list but cannot be placed (Mode S gives no position, nothing said placed them) stay in the aircraft list marked "not on map", so a transmission never comes from an aircraft that is simply missing.
- Facts are applied per message to each aircraft it is from or to; airport facts once per transmission. An aircraft's thread in the dashboard is the messages that concern it, and each message plays only its transmission's audio range (`audio_start_s` / `audio_end_s`).
- Measured on 12 real multi-call clips with `gpt-5.4-mini`: all 12 passed the word check (11 first try), none fell back. Attribution is the model's judgement and the small model sometimes merges a tower call and a pilot call into one transmission; set `EXTRACT_MODEL` to a stronger model to improve it.

### Aircraft state (Dec 2026)

Each aircraft is an object with a **state** (`parked`, `taxiing`, `holding`, `lined_up`, `taking_off`, `rollout`, `climbing`, `level`, `descending`, `inbound`, `outbound`, `overhead`, `crosswind`, `downwind`, `base`, `final`, `landing`), a confidence, the evidence for each change and a position with an uncertainty ring ([aircraft.py](src/sdr_aviation/aircraft.py)). Before, every message overwrote the aircraft's facts: on a replay 17 of 78 consecutive position changes of the same aircraft (22%) were physically impossible (air to ground in seconds, the circuit running backwards).

- **The model proposes, code checks.** The same per-clip call that splits the clip returns one state proposal per aircraft (new state, the messages that are the evidence, confidence, reason). Its context holds, for every aircraft, its current state and age, its last states and last messages, and the transponder (airborne/ground, altitude, trend).
- **Rules:** the new state must be reachable from the previous one over the state graph in the time that passed (each edge has a minimum number of seconds: `final` goes to `landing`, `rollout`, `taxiing` or `climbing` on a go-around, never to `downwind` in seconds); after 5 minutes without evidence anything is possible again; and it must agree with the transponder (a ground state cannot hold while the transponder says airborne).
- **An impossible proposal is accepted with low confidence and flagged** (`UNCERTAIN` tag, dashed ring), never silently applied and never silently dropped.
- **Between messages the transponder moves the displayed state on** (said "holding", now airborne and climbing: shown as climbing, low confidence).
- **Position:** the representative point of the state's zone (or the reporting point that was said) with a ring that grows with the time since evidence; ADS-B is exact.
- **Measure:** `uv run sdr-aviation state-check [--day D]` replays the stored documents and lists the impossible transitions. On 91 real clips (09:23-09:55 UTC, `gpt-5.4-mini`): 89 passed the word check (2 fell back), 51 state proposals gave 46 state changes, 43 possible and 3 impossible (6.5%; the old per-message facts had 22% impossible changes over a whole day, so the figures are not exactly comparable). The 3 are flagged low-confidence (for example CSN `final -> downwind` in 57 s) instead of being applied silently. The model proposes `unknown` fairly often (9 of 46) when it cannot decide.
- **States age on the map** (`aircraft.project`): pilots report only some legs, so an aircraft nobody hears moves on along its expected path (crosswind -> downwind -> base -> final -> landing -> rollout -> taxiing, takeoff -> climbing) and becomes `unknown` (no position, listed in "no position") after `STALE_S` without evidence; shown with low confidence. Before, CDK stayed on final for 9 minutes after "cleared to land". A low-confidence update that only repeats the current state does not reset its age, and a transponder sighting older than the call does not override it. The prompt gets `probably_now` per aircraft.
- **State and map position agree** (issue #43):
  - **Moving along a leg.** An aircraft on a circuit leg moves along it on the map (dead reckoning over the leg's usual duration), then turns onto the next leg, instead of standing on one point until the next call (CSN looked frozen on downwind). A spoken reporting point is not moved.
  - **Clearances expire.** A clearance is shown only while it fits the state: "cleared takeoff" ends once the aircraft climbs (CDJ reported base with "cleared takeoff" still on its card), a landing clearance ends at rollout, and "number two" ends at landing.
  - **Faster takeoff timings.** The graph lets a tight circuit reach downwind 70 s after takeoff. Measured: 84 and 104 s; the old 160 s minimum made the model keep CDJ on "climbing".
  - **Sequencing words.** The prompt says "number two, traffic ahead of you on final" puts the traffic on final, not the addressee, and that "report downwind / to base 28" are instructions, not positions.
  - **Landing sequence.** "Number two" links the aircraft to the one ahead of it. It is drawn behind that aircraft and moves up to number one when it lands.
  - **Analysis model** (same 91 clips from 11:30 on 2026-12-01, one run each):

    | | gpt-5.4-mini | gpt-5.4 | gpt-6.2-sol |
    |---|---|---|---|
    | impossible state changes | 7 | **3** | 6 |
    | "number two" read as a position | 4 | **0** | 1 |
    | circuit side invented | 13 | **0** | 0 |
    | clearance does not fit the state | 2 | **2** | 9 |

    gpt-5.4 is the best of the three for the air picture, at about 3 cents per clip (about 6k tokens). Set it with `EXTRACT_MODEL=gpt-5.4`.

### Every call of a clip is transcribed (Dec 2026)

The squelch often stays open through pauses (tower and pilots in one clip, 3-8 s of silence inside), and `gpt-4o-transcribe` then transcribes only **one** of the calls in the file, sometimes the first, sometimes the last, different on every run (the same unchanged file gave 9, 40, 42 and 57 words). So a clip is cut in the middle of every pause of at least `split_gap_s` (0.4 s, `audio.split_calls`; nothing is trimmed, short readbacks are kept), each call is transcribed in its own request, and a call that comes back empty or one word long is retried (`piece_retries`). The texts are joined one call per line; the log row keeps each call (`pieces`: start, text, attempts) and `incomplete`, the number of calls that were still empty after the retries, so a possible miss is visible. On the clips that were being cut, two runs now agree (e.g. 17/17 words instead of 10, and 12/12 instead of 8 to 22).

**Invented calls from tiny pieces.** A piece with almost no speech (0.1-0.4 s: a click, a breath) comes back as a whole, well-formed call: "Charlie Golf Mike, make left circuit" from 0.15 s, "Herzliya tower and VFR aircraft." from 0.15 s (the model echoes the alphabet of the prompt). Those invented callsigns were then snapped onto real aircraft. Real radio speech stays under ~6 words per second of speech, so a piece with more than `1 + max_words_per_s x speech_s` words is retried and, if still implausible, dropped; the row keeps it as `rejected`. On the 2026-12-01 11:30 clips this rejects 16 of 124 pieces, nearly all of them invented.

**Honest limits:** this cannot guarantee that nothing is missed (the model can still drop words inside a call, and weak audio stays weak). On the 9 labelled clips, which are mostly single calls, WER and callsigns found are within noise of the whole-clip method (0.6 / 0.4 / 0.3 s); a 0.2 s gap is harmful (one pass scored 267% WER from hallucinated text). The labels cannot measure completeness of multi-call clips: label some long multi-call clips (`label`), then run `eval` (variants `calls-0.6s` .. `calls-0.2s`). The optional `fuse` path is not split.

## Local (offline) backends

Both models can run locally; the defaults stay on OpenAI. In `config.toml` set `[transcribe] backend = "whisper-server"` and/or `[picture] backend = "llama-server"`, or point `SDR_CONFIG` at a copy of the file. `run` then starts the servers itself (`local-servers` runs them on their own).

```sh
brew install whisper-cpp llama.cpp
# weights go in models/ (git-ignored):
#  models/whisper/ivrit-large-v3-turbo.bin  <- huggingface.co/ivrit-ai/whisper-large-v3-turbo-ggml (ggml-model.bin)
#  models/llm/Qwen3-4B-Q4_K_M.gguf          <- huggingface.co/Qwen/Qwen3-4B-GGUF
```

Measured on an M4 (Nov 2026), on ~80 real transmissions: the Hebrew Whisper turbo runs at ~0.2x real time but its text is much worse than the cloud on this noisy AM audio (frequent "תודה רבה" hallucinations, missed callsigns), so **transcription stays on the cloud by default**. Qwen3-4B with schema-constrained JSON returns valid output every time (~7 s per call) and rarely invents a runway, but agrees with the cloud analysis on speaker only ~50% and callsign ~17% (the cloud is not ground truth). Qwen3-1.7B without constrained JSON was unusable. Installing llama.cpp upgrades the shared `ggml` library; if `whisper-server` then fails with a missing `libggml` error, run `brew reinstall whisper-cpp`.

## Domain knowledge used for accuracy

The radio traffic is structured, and that is built into three places:
- **Transcription prompt** ([transcribe.py](src/sdr_aviation/transcribe.py)): the NATO alphabet as spelled in Hebrew, "callsigns are three phonetic letters, mostly starting with Charlie but also Delta or Bravo (helicopters), rarely Alfa, Oscar, Hotel, sometimes only the last two", runways "1-0"/"2-8" and the common phraseology. It lists vocabulary and conventions only, never sample calls.
- **Rule-based callsign detector** ([phonetic.py](src/sdr_aviation/phonetic.py)): finds phonetic runs (fuzzy), maps 2-letter short forms to known aircraft (WK -> CWK), notes whether the callsign is at the start of the call or the end (end = usually the pilot answering), and rejects callsign letters the transcript does not support.
- **Reporting points and altitudes** ([waypoints.py](src/sdr_aviation/waypoints.py), [hebrew_numbers.py](src/sdr_aviation/hebrew_numbers.py)): Bazra (בצרה, the CTR entry/exit point) and the other CVFR point names are in the transcription vocabulary and detected by rule (prefixes like מבצרה; "בצהריים" is flagged as a likely mis-hearing of Bazra); 800 / 1200 / 1600 / 2000 are treated as altitudes in feet. Both feed rule hints to the analysis and fill a blank position / altitude when exactly one is spelled out.
- **Analysis rules** ([picture.py](src/sdr_aviation/picture.py)): start/end-of-call rule for tower vs pilot, wind comes with takeoff/landing clearances, "1-0"/"2-8" right after "runway" is the runway and never wind or altitude. Rule hints are appended to each transmission sent to the LLM.

On 8 hand-picked clips the domain prompt made repeated transcriptions agree on the callsign (e.g. "Charlie Whiskey Kilo" both times instead of different words), and the analysis resolved callsigns it previously missed. This was judged by consistency, not against ground truth, and the prompt can bias the model toward "Charlie": confirm with `label` + `eval`.

## Transcription models compared (Nov 2026, 7 labelled clips, mean word error; noise about +-5-8 points)

| Model | Error | Notes |
|---|---|---|
| `gpt-4o-transcribe` + domain prompt (**used**) | ~70-73% | first call of a clip usually right, later calls often lost |
| `gpt-transcribe` (newer, Jul 2026) | 92-96% | needs `languages=[...]`, optional `keywords`, and a context-style prompt in Hebrew (the old `language` + task-style prompt gave empty text). With those it is non-empty but still worse: it found 2 of 9 callsigns vs 4 of 9 for `gpt-4o-transcribe`, though it captures more of the calls in long multi-call clips |
| `gpt-4o-mini-transcribe` (also the 2025-12-15 version) | 340-400% | repeats the prompt back on weak audio |
| `gpt-4o-transcribe-diarize` | not scored | no prompt allowed, guessed English without a language hint |
| `gpt-audio-1.5` (audio chat model, long instruction) | 94-224% | best structure on multi-call clips (even found CXF in 071305) but often refuses, returns nothing or invents words |
| local ivrit.ai Whisper turbo | much worse | frequent "תודה רבה" hallucinations |

Without the domain prompt the same model scores 95-100%. Cutting clips at pauses, loudness normalisation, band-pass filtering and listing recently active callsigns did not help. `uv run sdr-aviation eval` reproduces the variant comparison.

**Deadline:** OpenAI documents that `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` and `whisper-1` shut down on **26 Feb 2027**, so `gpt-transcribe` (or a successor) has to be adopted before then; see the migration issue. Re-run `eval` on it periodically.

## Replay

`replay` plays every recorded transmission from the beginning on the dashboard as if it were live. It feeds the stored analyses (free, no API calls) to an empty picture in time order; the simulated clock runs `--speed` times faster than real time (default 10) and quiet stretches longer than `--idle-cap` real seconds (default 4) are skipped, so a morning of traffic plays in a few minutes. The page shows a REPLAY badge, follows the server's simulated clock (fading, "x min ago") and has an optional "play audio as it arrives" toggle (best at `--speed 1`). `--day 2026-11-30` limits it to one day; `--fresh` re-analyses the stored transcripts with the current rules (uses the LLM). **`--retranscribe`** transcribes every recording again with the current prompt (a few threads ahead, like a live queue) and then analyses it in order: the closest thing to watching the live system on old traffic (about 80 clips = 80 transcription + 80 analysis calls). Nothing is written to your real logs. Use `--port` if 8000 is busy.

**Controls in the page** (header, replay only): restart, pause/play, next call, and speed 1x / 2x / 5x / 10x / 30x, with a progress line and a calls counter. Keyboard: space = pause/play, right arrow = next call. While paused, "next" steps one call at a time. Restarting rewinds the picture and replays from a cache, so it costs no API calls. The same controls are available as `POST /api/replay` with `{"action": "pause|play|toggle|next|restart|speed", "speed": n}`.

## Dashboard design

A restrained tower-console look: graphite background, amber only for what is active (runway in use, the tower, the selected aircraft), hairline rules instead of cards. Typography is **B612 / B612 Mono** (the Airbus cockpit-display fonts) for labels and data and **IBM Plex Sans Hebrew** for transcripts; all three are open-licensed and bundled in `src/sdr_aviation/web/static/fonts/`, so the page text works offline. The map is a label-free dark base (Esri World Dark Gray; needs internet for the tiles only, Leaflet is bundled) with chart symbols drawn on top: runway with 10/28 labels, 5 NM extended centrelines, the circuit pattern (amber for the runway in use), reporting points (filled = mandatory, hollow = on request) and radar-style tracks with data blocks (diamond = airborne, square = on ground, dashed circle = position not reported). The side panel has two parts. At the top is one line per aircraft with its state (marked ESTIMATED when nothing was heard for a while, UNSURE at low confidence), landing number, clearance and altitude. Below is the radio conversation in time order, oldest first, following the newest call. Each message shows who spoke to whom and the state change it caused (e.g. CSN → base). Click a callsign to highlight its messages. The header shows frequency, runway in use, wind, QNH and UTC/local clocks.

## Audio ideas tried, and the correction step (Nov 2026, 7 labelled clips)

Cleaning up the audio before transcription did **not** help: slowing it to 80% speed (pitch-preserving) cut callsigns found from 44% to 11%, 65% speed to 30%; spectral-gating noise reduction was neutral (37% vs 44%, within noise); band-pass filtering and loudness normalisation were neutral or worse. The models were trained on natural-speed speech.

What did help is an **intermediate correction step** ([correct.py](src/sdr_aviation/correct.py)), following research on LLM error correction with hypotheses from two different speech systems and on biasing toward expected callsigns. For each recording it collects four transcriptions (gpt-4o-transcribe twice, gpt-transcribe, and gpt-4o-transcribe on noise-reduced audio), then an LLM fuses them given the glossary, the callsigns active on the frequency and the last calls, under strict "never invent" rules:

| | callsigns found | invented callsigns | word error |
|---|---|---|---|
| single transcription (today's default) | 56% (15/27) | 37% (7/19) | 75% |
| fusion, 4 hypotheses + active callsigns, `gpt-5.4` | **78% (21/27)** | **22% (5/23)** | 71% |
| fusion with `gpt-5.4-mini` | 56-63% | 50-56% | 86-93% |

The stronger model matters (the mini one invents text). The evidence is modest (7 clips, 27 callsigns), so it is **off by default**: set `[transcribe] fuse = true` in config.toml for live use (about 6 API calls per call, a few seconds of extra latency; model via `FUSE_MODEL`, default `gpt-5.4`), or watch it on old traffic with `uv run sdr-aviation replay --retranscribe --fuse`. The transcript row then keeps `text_raw`, `hypotheses` and `fusion_confidence`. `eval` has a `fuse-gpt-5.4` variant (without callsign context).
