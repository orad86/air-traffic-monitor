# Transcript schema: transmissions and messages

How one analysed clip is stored ([schema.py](../../src/air_traffic_monitor/schema.py)), and the checks its LLM answer must
pass ([resolve.py](../../src/air_traffic_monitor/resolve.py)).

## Why a clip is not one record

A clip can hold several transmissions (tower, pilots, readbacks), and **one tower burst can address several
aircraft** with a different instruction each: "CWC cleared to land 28, CSN number two, extend downwind". One record
per clip with one callsign cannot represent that: the whole text ended up in one aircraft's thread.

## Shape

```
clip -> transmissions[]  one burst of one speaker: speaker, audio range, shared airport facts
                          (runway in use, wind, QNH)
          -> messages[]  the part for specific aircraft: text and
                          aircraft[{callsign, role sender|addressee|mentioned, heard, match}]
     -> aircraft_updates[]  one state proposal per aircraft (see aircraft-state.md)
```

`data/log/DAY.transcript.jsonl` holds one such document per clip. `Tracker.ingest` returns one flat record per
message (`schema.flat_records`, message id `<clip>.<n>.<m>`), and `Tracker.apply` applies it to every sender and
addressee aircraft. Airport facts are applied once per transmission. Text, time and audio are derived from the
transcript row, never copied between stages.

An aircraft's thread on the dashboard is the messages whose `aircraft` list has it. Each message plays only its
transmission's audio range (`audio_start_s` / `audio_end_s`, set by `schema.set_audio_ranges`).

## One LLM call per clip, checked by code

The model (`EXTRACT_MODEL`) gets the speech pieces, the transponder traffic, each known aircraft's state and recent
messages, and the system prompt ([prompt.py](../../src/air_traffic_monitor/prompt.py)), and answers in a strict JSON
schema.

**Word check** (`schema.partition_ok`). The message texts, in order, must contain exactly the words of the pieces:
no word dropped between aircraft, none invented, none "corrected". Callsign corrections go into `aircraft.callsign`,
never into the text. A failed check is retried once. After that, every piece is kept as its own low-confidence
message (`resolve.fallback_transmissions`, `structure: "fallback"`): shown in the log, changes nothing in the
picture. Measured on 12 real multi-call clips with `gpt-5.4-mini`: all passed (11 at the first try).

**A callsign must be supported by the words** (`phonetic.supported`: equal, short form, letters in order, or one
letter off) whenever the message spells a callsign of two letters or more, even for an aircraft already known. A
lone "Charlie" counts for nothing. Without this check the model guesses from context and puts "Kilo November,
cleared for takeoff" on whichever aircraft is at the holding point (29% of assignments in one replay).

`match` records how the callsign was decided:

| `match` | Meaning |
|---|---|
| `exact` | the words spell it |
| `short_form` | the words spell its last two letters |
| `snapped` | a garbled callsign moved to the one known callsign close to it |
| `context` | the words name nobody; the model decided from the conversation |
| `none` | no aircraft |

A clean, fully spelled callsign is never moved onto another aircraft (see [transponder.md](transponder.md)).

**Low confidence changes nothing.** A message the model marks `low` is shown in the conversation but never updates
an aircraft or the airport.

**The words never override a newer measurement.** A position from the words that a newer transponder sighting
contradicts (said "holding point", transponder 2400 ft airborne) is kept with low confidence and a flag, and is not
drawn.

## Open follow-up

Labels and `eval` per transmission (completeness, attribution) do not exist yet.
