from sdr_aviation import waypoints as w


def ids(text):
    return {m.id for m in w.detect(text)}


def test_bazra_in_normal_use_and_with_prefixes():
    assert ids("מעל בצרה בגובה 1500") == {"BAZRA"}
    assert ids("יוצא מבצרה") == {"BAZRA"} and ids("מתקרב לבצרה") == {"BAZRA"}


def test_known_misheard_noon_is_an_uncertain_hint_only():
    m = w.detect("צ'רלי יאנקי שש בצהריים")
    assert [(x.id, x.exact) for x in m] == [("BAZRA", False)]
    assert w.fallback("צ'רלי יאנקי שש בצהריים") is None            # never forced from a mis-hearing


def test_other_points_and_two_word_names():
    assert ids("עובר קאנטרי קלאב") == {"KNTRY"} and ids("גני עם בגובה אלף") == {"GNYAM"}
    assert ids("מעל שפיים") == {"SFAIM"} and ids("ארנה") == {"ARENA"}


def test_unrelated_words_do_not_match():
    assert ids("בסיס מסלול שתיים שמונה עם הרוח צ'רלי וויסקי קילו") == set()
    assert w.hints("מגדל הרצליה") == ""


def test_hints_and_fallback_need_one_clear_point():
    assert "BAZRA (Bazra" in w.hints("בצרה פיינל") and w.fallback("מעל בצרה") == "BAZRA"
    assert w.fallback("בין בצרה לשפיים") is None                    # two points: ambiguous
