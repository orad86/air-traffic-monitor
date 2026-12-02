# Aircraft state

Each aircraft is a stateful object ([aircraft.py](../../src/air_traffic_monitor/aircraft.py), `Tracker._apply_state` in
[picture.py](../../src/air_traffic_monitor/picture.py)). Before this, every message overwrote the aircraft's facts, and on a
replay 22% of consecutive position changes of the same aircraft were physically impossible (air to ground in
seconds, the circuit running backwards).

## The object

- `state`: parked, taxiing, holding, lined_up, taking_off, rollout, climbing, level, descending, inbound, outbound,
  overhead, crosswind, downwind, base, final, landing, unknown.
- `state_conf`, `flags`, and `transitions` (each with its evidence).
- A position anchor: the representative point of the state's zone, or the reporting point that was said, with an
  uncertainty ring that grows with the time since the evidence. ADS-B positions are exact.
- `clearance`, `seq` / `follows` (landing sequence), `leg_ts` (when it entered its circuit leg).

## The model proposes, code checks

The clip's LLM call returns `aircraft_updates`: one proposal per aircraft (state, the messages that are its
evidence, confidence, reason, clearance, runway, ...). The prompt gives the model each aircraft's state and its age,
its last states and messages, where it probably is now (`probably_now`), and the transponder facts
(`prompt.state_view`).

`aircraft.validate` checks a proposal:

- **Reachable.** The new state must be reachable from the previous one over the state graph in the time that passed.
  Each edge has a **minimum** number of seconds: `final` goes to `landing`, `rollout`, `taxiing`, or `climbing` on a
  go-around, never to `downwind` in seconds. Keep the graph free of cheap shortcuts through a hub state
  (`test_no_shortcut_after_takeoff_or_go_around`). Takeoff to downwind is at least 70 s (measured 84 and 104 s on
  2026-12-01; the old 160 s forced wrong states).
- **Stale.** After `STALE_S` (300 s) without evidence, anything is possible again.
- **Consistent with the transponder.** A ground state cannot hold while a newer sighting says airborne, and the other
  way round.

**An impossible proposal is accepted with low confidence and flagged** (UNCERTAIN tag, dashed ring). It never jumps
silently and is never dropped silently. A low-confidence update that only repeats the current state does not reset
its age.

**Clearances expire** (`aircraft.clearance_fits`). A clearance is kept only while it fits the state: "cleared
takeoff" until airborne, a landing clearance until rollout, "number two" through the circuit. The model copies old
clearances from the prompt, so `_apply_state` checks them too.

## Between messages

**States age in the view** (`aircraft.project`, `view.project`). Pilots report only some legs, so an aircraft nobody
hears moves on along its expected path: crosswind -> downwind -> base -> final -> landing -> rollout -> taxiing, and
taking_off -> climbing. After `STALE_S` it shows `unknown` with no position. The stored state is not changed.

**A circuit leg is a line, not a point** (`aircraft.leg_progress`, `Airport.locate(progress=)`). An aircraft on a leg
moves along it over the leg's usual duration (`LEG_S`), with a ring of about 1 km, then turns onto the next leg. A
spoken reporting point is not moved.

**The transponder moves the displayed state on** (`aircraft.infer`). Said "holding", now airborne and climbing: shown
as climbing, low confidence, and the position from the words is dropped.

**Landing sequence** (`view.sequence`). "Number two" links an aircraft to the one ahead (`seq` / `follows`). It is
drawn behind its leader, never behind its own last report, and moves up a number when the leader lands
(`aircraft.landed`).

## Prompt rules instead of code

Agreed direction: the model owns the air picture from knowledge and rules in the prompt; code checks physics and
evidence but does not keep adding special-case corrections. A correction is deleted only after a paid measurement
shows the model no longer needs it.

Prompt-only rules (their code corrections were deleted in 0.0.28 after measuring 0 needed firings):

- a circuit side only when "left" or "right" is said;
- a descent in the circuit keeps the leg.

Still enforced in code, because gpt-5.4 still misread it twice in 91 clips: "number two, traffic ahead on final"
puts the **traffic** on final, not the addressee. `resolve.resolve_updates` moves an aircraft sequenced behind
traffic on a leg one leg back from that leg or any later one (`aircraft.sequenced_behind` / `behind`). Also a prompt
rule: "report downwind / join base" is an instruction, not a position.

## Measuring a prompt or model change

```sh
uv run air-traffic-monitor state-check [--day D]   # replay stored analyses, list impossible transitions
```

The reference set is the 91 clips of 2026-12-01 from 11:30, analysed on a fresh Tracker
(`replay --day 2026-12-01 --from 11:30 --fresh`). Compare impossible transitions (`state-check` and as applied),
correction firings, invented circuit sides, clearances that do not fit the state, and word-check fallbacks. The
numbers so far are in [experiments.md](../experiments.md#analysis-model-and-prompt-dec-2026). The default
`EXTRACT_MODEL` is gpt-5.4.
