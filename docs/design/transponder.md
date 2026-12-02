# Transponder traffic (1090 MHz)

The radio words are noisy; an aircraft's transponder is not. [transponder.py](../../src/air_traffic_monitor/transponder.py)
samples it with the same dongle and uses it to confirm what was said.

## Time-sharing one dongle

While the frequency is quiet, `capture.run_capture` leaves the voice stream for a short burst on 1090 MHz and comes
back:

- a burst starts only when the squelch has been idle for `quiet_s` and `interval_s` has passed since the last one,
  so a burst never starts while a call is open or hanging;
- the burst runs `dump1090-fa` for `dwell_s` seconds;
- afterwards `Squelch.rewarm()` lets the noise floor settle again;
- a failed burst never stops voice; bursts are disabled after 3 failures in a row.

Each burst is a row in `data/log/DAY.xpdr.jsonl`. `transponder.traffic_at(ts)` returns who was around at any moment,
so live runs, replays and `eval` all see the same traffic. The transcript log also keeps each aircraft's sighting
(`xpdr`), so a replay stays deterministic.

Measured on this dongle and the airband whip (Dec 2026):

- **Tuner auto gain hears nothing at 1090 MHz; fixed 49.6 dB works** (`[transponder] gain`).
- A 6 s burst returns 3-4 local aircraft with altitude, a flight ID in about half of them.
- `rtl_adsb` decoded about 100x fewer frames than `dump1090-fa`, so `dump1090-fa` is used.

## What it gives

**Callsign, altitude, climbing/level/descending, and the on-the-ground flag.** Most local general aviation has Mode S
*without* ADS-B, so there is **no position** for them; only the few ADS-B aircraft get an exact map position.
Aircraft whose transponder is off, or that no radar interrogates, do not appear. Hex addresses are mapped to
registrations with `data/reference/4x_aircraft.json` (the 4X rows of the public tar1090-db, `xpdr-db-update`),
because most replies carry no flight ID. Airliners and traffic above `max_alt_ft` are filtered out.

Air/ground is `transponder.status`: the ground flag, or at most 250 ft and neither climbing nor descending.

## The roster confirms, it does not gate

The bursts only *sample* the traffic: a few seconds a minute, and Mode S answers only when a radar interrogates. On
2026-12-01 an aircraft was seen in one burst out of three to five; CHP talked for 10 minutes unseen and DAV called 8
times before its first sighting. Treating the roster as the complete list dropped 32 of 60 clearly spelled callsigns
and moved 10 onto the wrong aircraft (issue #41). So
([resolve.resolve_aircraft](../../src/air_traffic_monitor/resolve.py), [view.aircraft_list](../../src/air_traffic_monitor/view.py)):

- A **clean** callsign (three letters spelled in the words, first letter in `phonetic.CALLSIGN_FIRST`: C, D, B, A,
  O, H) is kept even if no burst has seen it (`confirmed` false, shown as "No transponder seen yet", UNCERTAIN while
  heard only once). It is **never** re-assigned to a known aircraft one letter away, by the code or by the model:
  "Charlie Delta Kilo" is CDK even if only CDJ was seen.
- Only a **garbled** callsign (another first letter, or a two-letter short form) is snapped to the one known
  callsign close to it (`phonetic.closest`), else dropped.
- A transponder callsign is used only when the words support it (`phonetic.supported`). A spoken callsign is never
  rejected because it is not listed.

Measured on the same clips with the full pipeline: exact callsign matches 17 -> 49, messages with no aircraft
72 -> 40, snaps to another aircraft 20 -> 7. Cost: a callsign misheard twice the same way (CAV for DAV) still shows
as an unconfirmed aircraft.

## How long a sighting counts

| Key | Default | Meaning |
|---|---|---|
| `memory_s` | 1800 | a sighting keeps a callsign "known around" this long |
| `fresh_s` | 300 | its altitude and air/ground count only while it is this recent (`traffic_at` marks older ones `stale`) |
| `window_s` | 900 | the aircraft list is everyone heard on the radio or seen by the transponder in this window |

With bursts running, an aircraft heard once and never seen by a transponder is listed but not drawn (it may be a
mis-hearing). One never seen leaves the list once its state is unknown and nothing was heard for 5 minutes.

**Only a newer sighting decides.** A sighting decides air/ground and altitude only if it is newer than the evidence
for the aircraft's state, both when a message is applied (`picture._newer`) and on the map
(`view.merge_transponder`). Example: CDK said "vacating", and a sighting from before its landing clearance still said
airborne at 1500 ft; that old sighting must not put it back in the air.

## Speech-to-text hints

`[transponder] stt_hints = true` would also name the nearby callsigns in the speech prompt. It is **off**: weak audio
makes the models echo the prompt. Turn it on only if `eval --xpdr` (callsigns found, word error) shows a gain on
labelled clips captured with bursts running.
