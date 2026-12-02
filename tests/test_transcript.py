import json

from sdr_aviation import pipeline, replay, schema
from sdr_aviation import picture
from sdr_aviation.picture import Tracker
from tests.test_picture import BASE, CFG, FakeAPI, make, row, xpdr_log

# a tower burst with two instructions, then the first pilot's readback (words are English here to keep the test readable)
TOWER = "Charlie Whiskey Charlie cleared to land 28 wind 280 at 10. Charlie Sierra November number two extend downwind."
READBACK = "Charlie Whiskey Charlie cleared to land"
PIECES = [{"start_s": 0.0, "text": TOWER, "attempts": 1}, {"start_s": 7.0, "text": READBACK, "attempts": 1}]


def clip(n=1, pieces=PIECES, duration=10.0):
    return row(n, "\n".join(p["text"] for p in pieces)) | {"duration_s": duration, "pieces": pieces}


def aircraft(cs, role, heard=None):
    return {"callsign": cs, "role": role, "heard": heard}


def msg(text, aircraft, **facts):
    return {
        "aircraft": aircraft,
        "text": text,
        **{
            k: facts.get(k)
            for k in (
                "reply_to",
                "phase",
                "zone",
                "position_point",
                "runway",
                "circuit_side",
                "distance_nm",
                "altitude_ft",
                "origin",
                "destination",
                "aircraft_type",
                "position_note",
            )
        },
        "intent": facts.get("intent", "x"),
        "summary_en": "s",
    }


GOOD = {
    "transmissions": [
        {
            "speaker": "tower",
            "confidence": "high",
            "airport": {"runway_in_use": "28", "wind": "280/10", "qnh": None, "airport_ops": None},
            "messages": [
                msg(
                    "Charlie Whiskey Charlie cleared to land 28 wind 280 at 10.",
                    [aircraft("CWC", "addressee")],
                    phase="landing",
                    runway="28",
                    intent="landing clearance",
                ),
                msg(
                    "Charlie Sierra November number two extend downwind.",
                    [aircraft("CSN", "addressee")],
                    zone="downwind",
                    intent="extend downwind",
                ),
            ],
        },
        {
            "speaker": "aircraft",
            "confidence": "medium",
            "airport": {"runway_in_use": None, "wind": None, "qnh": None, "airport_ops": None},
            "messages": [msg(READBACK, [aircraft("CWC", "sender")], intent="readback")],
        },
    ]
}


def thread(snapshot, cs):
    """What the Aircraft tab shows for an aircraft: the messages that concern it (the UI rule)."""
    return [f["text"] for f in snapshot["feed"] if any(a["callsign"] == cs for a in f["aircraft"])]


def test_one_tower_burst_to_two_aircraft_each_thread_holds_only_its_own_message(tmp_path):
    t, _ = make(tmp_path)
    recs = t.ingest(clip(), FakeAPI(GOOD))
    assert [r["id"] for r in recs] == ["2026-11-30T080100Z.1.1", "2026-11-30T080100Z.1.2", "2026-11-30T080100Z.2.1"]
    s = t.snapshot()
    assert thread(s, "CWC") == ["Charlie Whiskey Charlie cleared to land 28 wind 280 at 10.", READBACK]
    assert thread(s, "CSN") == [
        "Charlie Sierra November number two extend downwind."
    ]  # NOT the clearance meant for CWC
    cwc, csn = t.aircraft["CWC"], t.aircraft["CSN"]
    assert cwc["phase"] == "landing" and cwc["runway"] == "28" and "zone" not in cwc  # each aircraft got its own facts
    assert csn["zone"] == "downwind" and "phase" not in csn
    assert s["airport"]["runway_in_use"] == "28" and s["airport"]["wind"] == "280/10"  # shared facts of the burst, once


def test_each_message_plays_its_transmissions_audio_range(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(clip(), FakeAPI(GOOD))
    f = t.snapshot()["feed"]
    assert [(x["audio_start_s"], x["audio_end_s"]) for x in f] == [
        (0.0, 7.0),
        (0.0, 7.0),
        (7.0, 10.0),
    ]  # the burst, shared by both messages
    assert f[2]["ts_utc"] == "2026-11-30T06:01:07+00:00" and f[2]["duration_s"] == 3.0


def test_transcript_document_is_logged_and_replays_without_the_llm(tmp_path):
    t, cfg = make(tmp_path)
    t.ingest(clip(), FakeAPI(GOOD))
    doc = json.loads(next((tmp_path / "l").glob("*.transcript.jsonl")).read_text())
    assert schema.validate(doc) == [] and doc["structure"] == "llm" and doc["clip"] == "2026-11-30T080100Z"
    assert [len(x["messages"]) for x in doc["transmissions"]] == [2, 1]
    assert doc["transmissions"][0]["messages"][1]["aircraft"][0] == {
        "callsign": "CSN",
        "role": "addressee",
        "heard": None,
        "match": "exact",
        "confirmed": False,
    }
    t2 = Tracker(cfg, root=tmp_path)  # fresh process
    assert thread(t2.snapshot(), "CSN") == ["Charlie Sierra November number two extend downwind."]
    assert t2.aircraft["CWC"]["phase"] == "landing" and t2.airport["wind"] == "280/10"


def test_mentioned_aircraft_are_not_tracked_and_not_in_their_thread(tmp_path):
    t, _ = make(tmp_path)
    answer = {
        "transmissions": [
            {
                "speaker": "aircraft",
                "confidence": "high",
                "airport": {},
                "messages": [
                    msg(
                        "Charlie Whiskey Charlie traffic Charlie Sierra November on base",
                        [aircraft("CWC", "sender"), aircraft("CSN", "mentioned")],
                    )
                ],
            }
        ]
    }
    t.ingest(row(1, "Charlie Whiskey Charlie traffic Charlie Sierra November on base"), FakeAPI(answer))
    assert (
        "CSN" not in t.aircraft
        and thread(t.snapshot(), "CSN") == []
        and thread(t.snapshot(), "CWC") == ["Charlie Whiskey Charlie traffic Charlie Sierra November on base"]
    )


def test_prompt_lists_the_pieces_and_labels_messages(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI(GOOD, {"callsign": "CWC"})
    t.ingest(clip(1), api)
    t.ingest(clip(2, [{"start_s": 0.0, "text": "Charlie Whiskey Charlie report"}], 3.0), api)
    p = api.prompts[0]
    assert "NEW CLIP [080100]" in p and f"[p1  0.0-7.0 s] {TOWER}" in p and f"[p2  7.0-10.0 s] {READBACK}" in p
    assert "[080100.1.2]" in api.prompts[1]  # earlier messages are labelled; recent lines name who each concerned
    assert (
        "tower CWC: Charlie Whiskey Charlie cleared to land 28" in api.prompts[1]
        and "tower CSN: Charlie Sierra November number two" in api.prompts[1]
    )


def drop_a_word(doc):
    bad = json.loads(json.dumps(doc))
    bad["transmissions"][0]["messages"][0]["text"] = (
        "Charlie Whiskey Charlie cleared to land 28 wind 280."  # lost "at 10"
    )
    return bad


def test_an_answer_that_drops_words_is_retried_then_accepted(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI(drop_a_word(GOOD), GOOD)
    recs = t.ingest(clip(), api)
    assert (
        len(api.prompts) == 2
        and len(recs) == 3
        and json.loads(next((tmp_path / "l").glob("*.transcript.jsonl")).read_text())["structure"] == "llm"
    )


def test_an_answer_that_never_matches_falls_back_and_keeps_every_word(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI(drop_a_word(GOOD), drop_a_word(GOOD))
    recs = t.ingest(clip(), api)
    assert [r["text"] for r in recs] == [TOWER, READBACK]  # one message per piece, nothing lost
    assert all(r["confidence"] == "low" and r["aircraft"] == [] and r["speaker"] == "unknown" for r in recs)
    assert t.snapshot()["aircraft"] == [] and [f["text"] for f in t.snapshot()["feed"]] == [
        TOWER,
        READBACK,
    ]  # shown, changes no state
    assert json.loads(next((tmp_path / "l").glob("*.transcript.jsonl")).read_text())["structure"] == "fallback"


def test_an_api_error_falls_back_too(tmp_path, monkeypatch):
    t, _ = make(tmp_path)
    monkeypatch.setattr(picture, "log_usage", lambda *a, **k: None)

    class Boom:
        chat = type(
            "C",
            (),
            {
                "completions": type(
                    "X", (), {"create": staticmethod(lambda **k: (_ for _ in ()).throw(RuntimeError("down")))}
                )
            },
        )

    recs = t.ingest(clip(), Boom())
    assert [r["text"] for r in recs] == [TOWER, READBACK]


def test_words_added_by_the_model_are_rejected(tmp_path):
    t, _ = make(tmp_path)
    bad = json.loads(json.dumps(GOOD))
    bad["transmissions"][1]["messages"][0]["text"] = READBACK + " roger"  # invented word
    recs = t.ingest(clip(), FakeAPI(bad, bad))
    assert [r["text"] for r in recs] == [TOWER, READBACK]


def test_old_transcription_rows_without_pieces_are_split_by_line(tmp_path):
    t, _ = make(tmp_path)
    old = row(1, f"{TOWER}\n{READBACK}") | {"duration_s": 10.0}  # a row from before per-call transcription
    recs = t.ingest(old, FakeAPI(GOOD))
    assert len(recs) == 3 and (recs[0]["audio_start_s"], recs[2]["audio_end_s"]) == (
        0.0,
        10.0,
    )  # no per-piece times: the whole clip


def test_empty_text_is_skipped(tmp_path):
    t, _ = make(tmp_path)
    assert t.ingest(row(1, "  \n "), FakeAPI()) == []


def test_roster_and_snapping_work_per_message(tmp_path):
    from datetime import datetime, timezone

    t, cfg = make(tmp_path)
    t.clock = lambda: datetime(2026, 11, 30, 6, 2, 0, tzinfo=timezone.utc)
    xpdr_log(
        tmp_path,
        cfg,
        [
            {"hex": "1", "callsign": "CWC", "ga": True, "alt_ft": 650, "msgs": 9, "vrate": 500},
            {"hex": "2", "callsign": "CSN", "ga": True, "alt_ft": 100, "msgs": 7},
        ],
    )
    # the tower uses the short form "Sierra November": CSN is the only aircraft around ending in SN
    first, second = "Charlie Whiskey Charlie cleared to land 28.", "Sierra November number two extend downwind."
    answer = {
        "transmissions": [
            {
                "speaker": "tower",
                "confidence": "high",
                "airport": {},
                "messages": [
                    msg(first, [aircraft("CWC", "addressee")]),
                    msg(second, [aircraft("CSN", "addressee", "Sierra November")]),
                ],
            }
        ]
    }
    recs = t.ingest(row(1, f"{first} {second}") | {"duration_s": 5.0}, FakeAPI(answer))
    csn = recs[1]["aircraft"][0]
    assert (
        csn["callsign"] == "CSN"
        and csn["match"] == "short_form"
        and csn["heard"] == "Sierra November"
        and csn["xpdr"]["status"] == "ground"
    )
    assert recs[0]["aircraft"][0]["xpdr"]["status"] == "airborne"  # per-aircraft transponder facts
    by = {a["callsign"]: a for a in t.snapshot()["aircraft"]}
    assert by["CSN"]["on_ground"] is True and by["CWC"]["on_ground"] is False


def test_letters_the_model_invented_are_replaced_by_what_was_heard(tmp_path):
    t, _ = make(tmp_path)
    text = "Charlie Sierra November number two"
    answer = {
        "transmissions": [
            {
                "speaker": "tower",
                "confidence": "high",
                "airport": {},
                "messages": [msg(text, [aircraft("CSX", "addressee")])],
            }
        ]
    }  # the model wrote CSX, the words say CSN
    assert t.ingest(row(1, text), FakeAPI(answer))[0]["callsign"] == "CSN"


def test_pending_picture_counts_a_transcribed_clip_as_done(tmp_path):
    cfg = CFG | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    tx = tmp_path / "l" / "2026-11-30.tx.jsonl"
    tx.parent.mkdir(parents=True)
    tx.write_text("\n".join(json.dumps(clip(n)) for n in (1, 2)) + "\n")
    assert [r["id"] for r in pipeline.pending_picture(cfg, tmp_path)] == ["2026-11-30T080100Z", "2026-11-30T080200Z"]
    t = Tracker(cfg, root=tmp_path)
    t.ingest(clip(1), FakeAPI(GOOD))
    assert [r["id"] for r in pipeline.pending_picture(cfg, tmp_path)] == ["2026-11-30T080200Z"]


def test_replay_loads_flat_records_from_transcripts_and_old_picture_rows(tmp_path):
    cfg = CFG | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    t = Tracker(cfg, root=tmp_path)
    t.ingest(clip(2), FakeAPI(GOOD))
    old = BASE | {
        "id": "2026-11-30T070000Z",
        "ts_utc": "2026-11-30T05:00:00+00:00",
        "ts_local": "x",
        "duration_s": 2.0,
        "audio": "a",
        "text": "old row",
        "callsign": "OLD",
    }
    (tmp_path / "l" / "2026-11-30.picture.jsonl").write_text(json.dumps(old) + "\n")
    recs = replay.load_records(cfg, tmp_path, day="2026-11-30")
    assert [r["id"] for r in recs] == [
        "2026-11-30T070000Z",
        "2026-11-30T080200Z.1.1",
        "2026-11-30T080200Z.1.2",
        "2026-11-30T080200Z.2.1",
    ]
    assert recs[1]["aircraft"][0]["callsign"] == "CWC"


def test_replay_caches_every_message_of_a_clip(tmp_path):
    t, _ = make(tmp_path)
    rec = {"id": "c", "ts_utc": "2026-11-30T06:01:00+00:00", "duration_s": 1.0}
    seen = []
    t._apply = lambda r: seen.append(r)
    out = [{"id": "c.1.1", "ts_utc": rec["ts_utc"]}, {"id": "c.1.2", "ts_utc": rec["ts_utc"]}]
    rp = replay.Replay(t, [rec], apply=lambda r: out)
    rp._play_one(rec)  # analysed once ...
    seen.clear()
    rp._play_one(rec)  # ... and replayed from the cache: both messages are applied again
    assert [r["id"] for r in seen] == ["c.1.1", "c.1.2"]


def _strict(node, path="schema"):
    """OpenAI strict structured outputs: every object lists all its properties as required, and forbids extras."""
    bad = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            if node.get("additionalProperties") is not False or sorted(node.get("required", [])) != sorted(
                node.get("properties", {})
            ):
                bad.append(path)
        for k, v in node.items():
            bad += _strict(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            bad += _strict(v, f"{path}[{i}]")
    return bad


def test_llm_schema_is_valid_for_strict_structured_outputs():
    assert _strict(picture.SCHEMA) == []
    assert set(schema.MESSAGE_KEYS) | {"aircraft", "text"} == set(picture.MESSAGE_SCHEMA["properties"])  # what was said
    assert {"callsign", "state", "messages", "confidence", "reason"} | set(schema.UPDATE_KEYS) == set(
        picture.UPDATE_SCHEMA["properties"]
    )
    assert set(picture.UPDATE_SCHEMA["properties"]["state"]["enum"]) == set(
        __import__("sdr_aviation.aircraft", fromlist=["x"]).STATES
    )
    assert set(picture.SCHEMA["properties"]) == {"transmissions", "aircraft_updates"}


def test_prompt_describes_transmissions_messages_and_the_verbatim_rule():
    s = picture.SYSTEM
    assert (
        "TRANSMISSIONS" in s and "MESSAGES" in s and "VERBATIM" in s and "CWC cleared to land 28, CSN number two" in s
    )
    assert 'role "sender"' in s and "mentioned" in s


def test_short_forms_expand_to_the_one_known_aircraft_and_lone_letters_are_dropped(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "Charlie Whiskey Kilo downwind"), FakeAPI({"callsign": "CWK", "zone": "downwind"}))
    text = "Whiskey Kilo number two"  # the short form of CWK
    ans = {
        "transmissions": [
            {
                "speaker": "tower",
                "confidence": "high",
                "airport": {},
                "messages": [msg(text, [aircraft("WK", "addressee")])],
            }
        ]
    }
    a = t.ingest(row(2, text), FakeAPI(ans))[0]["aircraft"][0]
    assert a["callsign"] == "CWK" and a["match"] == "short_form"
    lone = {
        "transmissions": [
            {
                "speaker": "aircraft",
                "confidence": "high",
                "airport": {},
                "messages": [msg("Charlie", [aircraft("C", "mentioned")])],
            }
        ]
    }
    assert t.ingest(row(3, "Charlie"), FakeAPI(lone))[0]["aircraft"][0]["callsign"] is None


# ---- the replay mismatches: radio says one thing, the aircraft list shows another ---------------------------------------
def only(text, callsign, role="addressee", speaker="tower"):
    return {
        "transmissions": [
            {
                "speaker": speaker,
                "confidence": "high",
                "airport": {},
                "messages": [msg(text, [aircraft(callsign, role)], phase="takeoff")],
            }
        ]
    }


def test_a_call_whose_words_spell_another_callsign_is_not_given_to_a_known_aircraft(tmp_path):
    """'Kilo November, cleared for takeoff' was attributed to CWH, the aircraft that happened to be at the holding point."""
    t, _ = make(tmp_path)
    t.ingest(
        row(1, "Charlie Whiskey Hotel holding point"),
        FakeAPI({"callsign": "CWH", "phase": "holding", "zone": "holding_point"}),
    )
    r = t.ingest(
        row(2, "Kilo November cleared for takeoff"), FakeAPI(only("Kilo November cleared for takeoff", "CWH"))
    )[0]
    assert r["callsign"] is None and r["aircraft"][0]["match"] == "none"
    assert (
        t.aircraft["CWH"]["phase"] == "holding" and len(t.aircraft["CWH"]["history"]) == 1
    )  # nothing was applied to CWH
    assert "CKN" not in t.aircraft and "KN" not in t.aircraft


def test_match_labels_say_how_the_aircraft_was_found(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "Charlie Alpha Uniform radio check"), FakeAPI({"callsign": "CAU"}))
    ok = t.ingest(row(2, "Charlie Alpha Uniform wind calm"), FakeAPI(only("Charlie Alpha Uniform wind calm", "CAU")))[0]
    assert ok["aircraft"][0]["match"] == "exact"
    close = t.ingest(
        row(3, "Yankee Alpha Uniform report downwind"), FakeAPI(only("Yankee Alpha Uniform report downwind", "CAU"))
    )[0]
    assert close["callsign"] == "CAU" and close["aircraft"][0]["match"] == "snapped"  # a garbled first letter, one off
    clean = t.ingest(
        row(4, "Charlie Yankee Uniform report downwind"), FakeAPI(only("Charlie Yankee Uniform report downwind", "CAU"))
    )[0]
    assert (
        clean["callsign"] == "CYU" and clean["aircraft"][0]["match"] == "exact"
    )  # clearly spelled: a different aircraft, never re-assigned
    ctx = t.ingest(row(5, "cleared to land"), FakeAPI(only("cleared to land", "CAU")))[0]
    assert ctx["callsign"] == "CAU" and ctx["aircraft"][0]["match"] == "context"  # the words name nobody


def test_radio_position_that_the_transponder_contradicts_is_not_shown(tmp_path):
    from datetime import datetime, timezone

    t, cfg = make(tmp_path)
    t.clock = lambda: datetime(2026, 11, 30, 6, 2, 0, tzinfo=timezone.utc)
    xpdr_log(
        tmp_path,
        cfg,
        [
            {"hex": "1", "callsign": "CWH", "ga": True, "alt_ft": 2400, "msgs": 9},  # airborne at 2400 ft
            {"hex": "2", "callsign": "CSN", "ga": True, "alt_ft": 100, "msgs": 9},
        ],
    )  # on the ground
    t.ingest(
        row(1, "Charlie Whiskey Hotel holding point"),
        FakeAPI({"callsign": "CWH", "phase": "holding", "zone": "holding_point"}),
    )
    t.ingest(
        row(1, "Charlie Sierra November downwind"), FakeAPI({"callsign": "CSN", "phase": "circuit", "zone": "downwind"})
    )
    by = {a["callsign"]: a for a in t.snapshot()["aircraft"]}
    for cs in ("CWH", "CSN"):
        assert (
            by[cs]["radio_conflict"] is True and "lat" not in by[cs] and "zone" not in by[cs] and "phase" not in by[cs]
        )
    assert by["CWH"]["on_ground"] is False and by["CWH"]["altitude_ft"] == 2400 and by["CSN"]["on_ground"] is True
    assert t.aircraft["CWH"]["zone"] == "holding_point"  # the stored radio history is untouched


def test_consistent_radio_and_transponder_keep_the_position(tmp_path):
    from datetime import datetime, timezone

    t, cfg = make(tmp_path)
    t.clock = lambda: datetime(2026, 11, 30, 6, 2, 0, tzinfo=timezone.utc)
    xpdr_log(tmp_path, cfg, [{"hex": "1", "callsign": "CWC", "ga": True, "alt_ft": 800, "msgs": 9}])
    t.ingest(
        row(1, "Charlie Whiskey Charlie downwind"), FakeAPI({"callsign": "CWC", "phase": "circuit", "zone": "downwind"})
    )
    a = t.snapshot()["aircraft"][0]
    assert a["zone"] == "downwind" and "lat" in a and "radio_conflict" not in a
