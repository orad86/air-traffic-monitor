from sdr_aviation import schema as sc

PIECES = [
    {"start_s": 0.0, "end_s": 6.0, "text": "CWC cleared to land 28, wind 280 at 10. CSN number two, extend downwind."},
    {"start_s": 6.0, "end_s": 9.0, "text": "CWC cleared to land."},
]


def tx(*msgs, speaker="tower", airport=None):
    return {
        "n": 0,
        "speaker": speaker,
        "confidence": "high",
        "airport": airport or {},
        "messages": [{"aircraft": a, "text": t} for a, t in msgs],
    }


A = lambda cs, role="addressee", **k: {"callsign": cs, "role": role, "heard": cs, "match": "exact", **k}


def test_words_ignore_case_punctuation_and_hebrew_apostrophes():
    assert sc.words("CWC, Cleared to-land 28!") == ["cwc", "cleared", "to", "land", "28"]
    assert sc.words("צ'רלי וויסקי") == sc.words("צרלי וויסקי") == ["צרלי", "וויסקי"]
    assert sc.words("") == [] and sc.words(None) == []


def test_partition_ok_needs_every_word_once_in_order():
    t1 = tx(([A("CWC")], "CWC cleared to land 28, wind 280 at 10."), ([A("CSN")], "CSN number two, extend downwind."))
    t2 = tx(([A("CWC", "sender")], "CWC cleared to land."), speaker="aircraft")
    assert sc.partition_ok([p["text"] for p in PIECES], [t1, t2])
    dropped = tx(([A("CWC")], "CWC cleared to land 28, wind 280 at 10."))  # CSN's part is missing
    assert not sc.partition_ok([p["text"] for p in PIECES], [dropped, t2])
    invented = tx(
        ([A("CWC")], "CWC cleared to land 28, wind 280 at 10 and report final."),
        ([A("CSN")], "CSN number two, extend downwind."),
    )
    assert not sc.partition_ok([p["text"] for p in PIECES], [invented, t2])
    assert not sc.partition_ok([p["text"] for p in PIECES], [t2, t1])  # order matters


def test_locate_gives_each_transmission_its_audio_range():
    t1 = tx(([A("CWC")], "CWC cleared to land 28, wind 280 at 10."), ([A("CSN")], "CSN number two, extend downwind."))
    t2 = tx(([A("CWC", "sender")], "CWC cleared to land."), speaker="aircraft")
    ts = [t1, t2]
    sc.locate(PIECES, ts, 9.0)
    assert (ts[0]["t0_s"], ts[0]["t1_s"]) == (0.0, 6.0) and (ts[1]["t0_s"], ts[1]["t1_s"]) == (6.0, 9.0)
    assert ts[0]["text"] == "CWC cleared to land 28, wind 280 at 10. CSN number two, extend downwind."


def test_locate_a_transmission_that_spans_two_pieces():
    pieces = [
        {"start_s": 0.0, "end_s": 3.0, "text": "one two three"},
        {"start_s": 3.0, "end_s": 7.0, "text": "four five six"},
    ]
    ts = [tx(([], "one two three four five six"))]
    sc.locate(pieces, ts, 7.0)
    assert (ts[0]["t0_s"], ts[0]["t1_s"]) == (0.0, 7.0)


def test_pieces_of_uses_stored_pieces_else_lines():
    row = {
        "duration_s": 9.0,
        "pieces": [
            {"start_s": 0.0, "text": "a b", "attempts": 1},
            {"start_s": 4.0, "text": "", "attempts": 3},
            {"start_s": 6.0, "text": "c d", "attempts": 2},
        ],
    }
    p = sc.pieces_of(row)
    assert (
        [x["text"] for x in p] == ["a b", "c d"]
        and p[0]["end_s"] == 6.0
        and p[1]["end_s"] == 9.0
        and p[1]["attempts"] == 2
    )
    legacy = sc.pieces_of({"duration_s": 5.0, "text": "first call\n\nsecond call\n"})
    assert [x["text"] for x in legacy] == ["first call", "second call"] and "start_s" not in legacy[0]


DOC = {
    "schema_version": 1,
    "clip": "2026-12-01T094451Z",
    "ts_utc": "2026-12-01T09:44:51+00:00",
    "ts_local": "2026-12-01T11:44:51+02:00",
    "duration_s": 9.0,
    "audio": "data/audio/2026-12-01/094451.wav",
    "structure": "llm",
    "incomplete": 0,
    "pieces": PIECES,
    "transmissions": [
        {
            "n": 1,
            "speaker": "tower",
            "t0_s": 0.0,
            "t1_s": 6.0,
            "confidence": "high",
            "airport": {"runway_in_use": "28", "wind": "280/10"},
            "messages": [
                {
                    "aircraft": [A("CWC", xpdr={"alt_ft": 600})],
                    "text": "CWC cleared to land 28",
                    "intent": "landing clearance",
                },
                {"aircraft": [A("CSN"), A("DAV", "mentioned")], "text": "CSN number two", "intent": "sequence"},
            ],
        },
        {
            "n": 2,
            "speaker": "aircraft",
            "t0_s": 6.0,
            "t1_s": 9.0,
            "confidence": "medium",
            "messages": [{"aircraft": [A("CWC", "sender")], "text": "CWC cleared to land", "intent": "readback"}],
        },
    ],
}


def test_flat_records_one_per_message_airport_facts_once_per_burst():
    recs = sc.flat_records(DOC)
    assert [r["id"] for r in recs] == ["2026-12-01T094451Z.1.1", "2026-12-01T094451Z.1.2", "2026-12-01T094451Z.2.1"]
    r1, r2, r3 = recs
    assert (
        r1["callsign"] == "CWC"
        and r1["xpdr"] == {"alt_ft": 600}
        and r1["runway_in_use"] == "28"
        and r1["wind"] == "280/10"
    )
    assert (
        r2["callsign"] == "CSN" and r2["runway_in_use"] is None and r2["wind"] is None
    )  # applied once, with the first message
    assert [a["callsign"] for a in r2["aircraft"]] == ["CSN", "DAV"]
    assert r3["callsign"] == "CWC" and r3["speaker"] == "aircraft" and r3["ts_utc"] == "2026-12-01T09:44:57+00:00"
    assert (
        r3["audio_start_s"] == 6.0
        and r3["audio_end_s"] == 9.0
        and r3["duration_s"] == 3.0
        and r3["clip"] == DOC["clip"]
    )
    assert sc.clip_of(r2["id"]) == DOC["clip"] and sc.clip_of(DOC["clip"]) == DOC["clip"]


def test_an_update_rides_on_a_message_of_its_own_aircraft():
    # the model cites message 2 (CSN's) as evidence for CWC: the update goes on CWC's last message instead
    doc = DOC | {"aircraft_updates": [{"callsign": "CWC", "state": "final", "messages": [2]}]}
    recs = sc.flat_records(doc)
    assert [len(r.get("updates", [])) for r in recs] == [0, 0, 1]
    csn = DOC | {"aircraft_updates": [{"callsign": "CSN", "state": "downwind", "messages": [2]}]}
    assert [len(r.get("updates", [])) for r in sc.flat_records(csn)] == [0, 1, 0]


def test_primary_is_sender_then_first_addressee_never_mentioned():
    assert sc.primary([A("X", "mentioned"), A("Y", "addressee"), A("Z", "sender")])["callsign"] == "Z"
    assert sc.primary([A("X", "mentioned"), A("Y", "addressee")])["callsign"] == "Y"
    assert sc.primary([A("X", "mentioned"), A(None, "addressee")]) is None


def test_validate():
    assert sc.validate(DOC) == []
    bad = {
        **DOC,
        "schema_version": 9,
        "transmissions": [
            {
                "n": 1,
                "speaker": "pilot",
                "messages": [{"aircraft": [{"callsign": "X", "role": "boss", "match": "maybe"}], "text": "t"}],
            }
        ],
    }
    problems = sc.validate(bad)
    assert len(problems) == 4 and any("role" in p for p in problems) and any("speaker" in p for p in problems)
