from sdr_aviation import phonetic as p

KNOWN = {"CWK": 5, "CSN": 2, "CDJ": 3, "CAB": 6}


def test_three_letter_callsign_and_position_in_call():
    h = p.hints("צ'רלי וויסקי קילו, דוחכם אורך.", KNOWN)
    assert "CWK (known; start of call)" in h
    end = p.hints("פונה שמאלה לנחיתה, צ'רלי דלתא ג'ולייט", KNOWN)
    assert "CDJ (known" in end and "end of call (usually the pilot" in end


def test_short_form_resolves_to_known_callsign():
    assert p.resolve(p.candidates("וויסקי קילו בפיינל"), KNOWN) == [("CWK", "short form of known")]


def test_garbled_charlie_before_two_letters_gives_c_prefix():
    assert p.candidates("צלה גולף ויקטור, אלף מאתיים")[0].letters == "CGV"


def test_latin_registration_and_fuzzy_spelling():
    assert p.candidates("4X-CAB עברת למצב ידני")[0].letters == "CAB"
    assert p.letter_for("וויסקי") == "W" and p.letter_for("ויסקי") == "W" and p.letter_for("שלום") is None


def test_no_callsign_in_plain_phrases():
    assert p.hints("מסלול 28 הרצליה מגדל", KNOWN) == ""


def test_validate_rejects_invented_letters():
    assert p.validate("CJD", "צ'רלי ג'ולייט פיינל", KNOWN) == "CJ"      # D was never said
    assert p.validate("CWK", "וויסקי קילו", KNOWN) == "CWK"             # known aircraft, short form heard
    assert p.validate("CAV", "צ'רלי אלפא ויקטור בחליפה", KNOWN) == "CAV"
    assert p.validate("CXY", "מסלול שתיים שמונה", KNOWN) is None          # nothing phonetic was heard
    assert p.validate(None, "צ'רלי", KNOWN) is None


def test_fallback_only_for_one_clear_callsign():
    assert p.fallback("צ'רלי וויסקי קילו עם הרוח", {}) == "CWK"            # three letters, starts with C
    assert p.fallback("וויסקי קילו עם הרוח", {}) is None                  # only the short form: ambiguous
    assert p.fallback("צ'רלי דלתא ג'ולייט, צ'רלי וויסקי קילו", {}) is None  # two different callsigns
    assert p.fallback("זולו קילו ויקטור", {}) is None                      # first letter is not a callsign start, not known
    assert p.fallback("דלתא קילו ויקטור", {"DKV": 1}) == "DKV"


def test_callsign_words_and_support():
    from sdr_aviation import phonetic
    assert phonetic.callsign_words("CWK") == "צ'רלי וויסקי קילו"
    t = "צ'רלי וויסקי קילו עם הרוח"
    assert phonetic.supported("CWK", t)                # spelled out
    assert phonetic.supported("CWC", t)                # one letter off
    assert not phonetic.supported("CSN", t)            # a different aircraft
    assert phonetic.supported("CWK", "וויסקי קילו")    # short form: last two letters
    assert not phonetic.supported("CWK", "שפיים בצרה")  # no callsign spoken at all


def test_callsigns_start_with_c_d_b_and_rarely_a_o_h():
    from sdr_aviation import phonetic
    for first, word in (("C", "צ'רלי"), ("D", "דלתא"), ("B", "ברבו"), ("A", "אלפא"), ("O", "אוסקר"), ("H", "הוטל")):
        assert phonetic.fallback(f"{word} וויסקי קילו", {}) == f"{first}WK", first          # a unique spelled-out callsign
    assert phonetic.fallback("זולו וויסקי קילו", {}) is None                              # Z is not a callsign start
    assert phonetic.fallback("דלתא וויסקי קילו", {"DWK": 1}) == "DWK"
    assert "unusual" in phonetic.hints("זולו וויסקי קילו", {})                              # a label, not a rejection
    assert "unusual" not in phonetic.hints("דלתא וויסקי קילו", {})


def test_closest_roster_callsign():
    from sdr_aviation import phonetic
    roster = ["CWC", "CSN", "DAV"]
    assert phonetic.closest("CWX", roster) == "CWC"              # one letter off
    assert phonetic.closest("CWN", roster) is None               # one letter off CWC and off CSN: a tie, do not guess
    assert phonetic.closest("CSX", roster) == "CSN"
    assert phonetic.closest("CSN", ["CWC"]) is None              # only the first letter in common (C is the usual one)
    assert phonetic.closest("BDA", roster) is None               # nothing within 1 letter
    assert phonetic.closest("CWK", ["CWC", "CWH"]) is None       # tie: do not guess
    assert phonetic.closest("SN", roster) == "CSN"               # short form: exact last two letters
    assert phonetic.closest("SX", roster) is None                # one wrong letter of two is too weak
    assert phonetic.closest("CWX", []) is None


def test_supported_accepts_dropped_letters_but_not_a_different_callsign():
    from sdr_aviation import phonetic
    assert phonetic.supported("CHA", "צ'רלי אלפא תיקשר")           # "Charlie Alpha": the speech model dropped the Hotel
    assert phonetic.supported("CHA", "צ'רלי הוטל אלפא")
    assert not phonetic.supported("CWH", "קילו נובמבר מותר להמריא")  # Kilo November is not CWH
    assert not phonetic.supported("CHA", "צ'רלי סיירה צ'רלי רומיאו")
    assert not phonetic.supported("CHA", "צ'רלי")                   # a lone Charlie says nothing about who it is
    assert phonetic.spelled("הרצליה מגדל וצ'רלי") == [] and phonetic.spelled("צ'רלי וויסקי") == ["CW"]
