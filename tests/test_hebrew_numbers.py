from sdr_aviation import hebrew_numbers as hn


def test_numbers_and_standard_altitudes():
    assert hn.numbers(["אלפיים"]) == ["2000"] and hn.numbers(["אלף", "שש", "מאות"]) == ["1600"]
    assert hn.altitudes("גובה אלף מאתיים מעל בצרה") == [1200]
    assert hn.altitudes("שמונה מאות אלפיים") == [800, 2000]
    assert hn.altitudes("מסלול 28 רוח 110 שבע קשרים") == []                    # wind/runway are not altitudes
    assert hn.altitudes("1600 אחרי בצרה") == [1600]
