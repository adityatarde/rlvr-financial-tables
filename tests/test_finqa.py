"""FinQA rendering helpers. Pure functions only: no download needed."""

from rlvr_fin.finqa import _clean_text, _parse_display, _spread_header, render


def test_quotes_keep_the_word_they_touch():
    # The left quote of S&P is written "201cs&p": the s belongs to S&P.
    assert _clean_text("( 201cs&p 500 index 201d )") == '( "s&p 500 index " )'
    assert _clean_text("( 201cfifo 201d )") == '( "fifo " )'
    assert _clean_text("the 201dsurvivors 201d") != ""
    assert _clean_text("company 2019s sales") == "company's sales"
    assert _clean_text("in 2013 and 2014") == "in 2013 and 2014"  # years stay


def test_header_spreads_only_over_provably_equal_spans():
    sub = ["In millions", "Cost", "Fair", "Cost", "Fair"]
    assert _spread_header(["", "2012", "2011"], 5, sub) == ["", "2012", "2012", "2011", "2011"]
    # A sub-header that does not repeat: the spans are unknown.
    assert _spread_header(["", "Base", "Indexed"], 7,
                          ["Co", "12/05", "12/06", "12/07", "12/08", "12/09", "12/10"]) is None
    # An empty group label is a placeholder, not a group.
    assert _spread_header(["", "", "Payments due"], 9, ["x"] * 9) is None
    # Columns that do not divide evenly.
    assert _spread_header(["", "Pension", "Other"], 4, ["", "US", "Intl", "Benefits"]) is None


def test_unspreadable_header_becomes_a_caption():
    entry = {"table_ori": [["", "Pension", "Other"], ["(Millions)", "US", "Intl", "Benefits"],
                           ["2016", "$987", "$205", "$141"]], "pre_text": [], "post_text": []}
    table = render(entry).split("Table:\n")[1]
    assert table.startswith("(column groups: Pension; Other)\n(Millions) | US | Intl | Benefits")


def test_display_parsing():
    assert _parse_display("15.7%") == 15.7
    assert _parse_display("$ 56.7 million") == 56.7
    assert _parse_display("1.371:1") == 1.371
