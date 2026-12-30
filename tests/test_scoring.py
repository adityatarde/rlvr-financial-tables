"""The scorer is the reward function. These cases include the outputs an RL
policy would try if they paid: hedging, listing candidates, wrong forms, and the
edge cases the M2 review found."""

import pytest

from rlvr_fin.scoring import (
    classify_failure,
    extract_answer,
    parse_number,
    relaxed_match,
    round_half_up,
    score,
    strict_match,
    old_band_match,
)


def test_parse_number_formats():
    assert parse_number("1,234") == 1234
    assert parse_number("$15.7") == 15.7
    assert parse_number("(1,234.5)") == -1234.5
    assert parse_number("−3") == -3
    assert parse_number("abc") is None


def test_extract_plain_and_decorated():
    assert extract_answer("work...\nAnswer: 15.7").value == 15.7
    assert extract_answer("**Answer:** 15.7%").value == 15.7
    assert extract_answer("Answer: $\\boxed{15.7}$").value == 15.7
    assert extract_answer("answer: (2,100)").value == -2100
    assert extract_answer("Final Answer: 15.7").value == 15.7
    assert extract_answer("- Answer: 15.7").value == 15.7
    assert extract_answer("1. Answer: 15.7").value == 15.7


def test_every_dash_is_a_minus():
    # An en dash used as a minus once parsed as +3000: a silent sign flip.
    for dash in "–—−‒":
        assert extract_answer(f"Answer: {dash}3,000").value == -3000


def test_comma_decimals_are_not_misread():
    assert extract_answer("Answer: 15,7").status == "multiple_numbers"   # not 157
    assert extract_answer("Answer: 1,5.7").status == "multiple_numbers"  # not 15.7
    assert extract_answer("Answer: 1,234,567.5").value == 1234567.5


def test_format_failures():
    assert extract_answer("The growth is 15.7%.").status == "no_answer"
    assert extract_answer("Answer: 15.7 or 15.8").status == "multiple_numbers"
    assert extract_answer("Answer: 15.7\nAnswer: 15.8").status == "multiple_answers"
    assert extract_answer("Answer: about fifteen").status == "unparseable"
    assert extract_answer("Answer: 15-16").status == "multiple_numbers"


def test_repeated_identical_answer_is_allowed():
    assert extract_answer("Answer: 15.7\n...\nAnswer: 15.7").status == "ok"


def test_round_half_up_differs_from_python_round():
    assert round(2.675, 2) == 2.67  # binary float plus banker's rounding
    assert round_half_up(2.675, 2) == 2.68
    assert round_half_up(0.125, 2) == 0.13
    assert round_half_up(-2.675, 2) == -2.68  # halves away from zero


def test_long_numbers_do_not_crash():
    # Once raised decimal.InvalidOperation, which would end a GRPO run.
    s = score("Answer: 1" + "0" * 40, 15.7, 15.7, 1, "percent")
    assert not s["relaxed"] and s["failure"] in {"other", "decimal_dropped"}


def test_relaxed_is_right_value_at_requested_precision():
    assert relaxed_match(15.7, 15.7068, 1, "percent")
    assert relaxed_match(15.71, 15.7068, 1, "percent")       # extra decimals are fine
    assert not relaxed_match(15.8, 15.7068, 1, "percent")    # within 1%, but wrong
    assert relaxed_match(0.157, 15.7068, 1, "percent")       # fraction form
    assert not relaxed_match(0.157, 15.7068, 1, "value")     # not for non-percent
    # A thousands answer one unit off is an arithmetic slip, not a near-hit.
    assert not relaxed_match(-2995, -3005, 0, "value")
    assert relaxed_match(-3005, -3005, 0, "value")


def test_old_band_is_max_of_1pct_and_half_unit():
    assert old_band_match(15.8, 15.7068, 1, "percent")       # within 1%
    assert old_band_match(-2995, -3005, 0, "value")
    assert not old_band_match(16.4, 15.7068, 1, "percent")
    # For small golds, half a unit is wider than 1%: the correctly rounded
    # answer must pass (the 1%-only version failed the gold itself).
    assert old_band_match(-3.3, -3.2534, 1, "percent")
    assert old_band_match(0.157, 15.7068, 1, "percent")


def test_finqa_uses_relative_tolerance():
    assert relaxed_match(15.75, 15.7068, None, "percent")    # within 1%
    assert relaxed_match(0.1575, 15.7068, None, "percent")
    assert not relaxed_match(16.0, 15.7068, None, "percent")
    # The benchmark's own display answer counts even when coarser than 1%.
    s = score("Answer: 14", 14.46, 14.0, None, "percent")
    assert s["relaxed"] and s["strict"] is None


def test_strict_requires_requested_precision_and_form():
    assert strict_match(15.7, 15.7, 1)
    assert not strict_match(15.71, 15.7, 1)   # more decimals than asked for
    assert not strict_match(15.8, 15.7, 1)
    assert not strict_match(0.157, 15.7, 1)   # fraction instead of percent
    assert strict_match(-3005, -3005, 0)


def test_classify_failure_order_and_categories():
    d = {"wrong_cell": [11.826], "wrong_operation": [3000.0]}
    ok = extract_answer
    assert classify_failure(ok("Answer: 11.8"), 15.7068, d, 1, "percent") == "wrong_cell"
    assert classify_failure(ok("Answer: 3,000"), 15.7068, d, 1, "percent") == "wrong_operation"
    assert classify_failure(ok("Answer: -15.7"), 15.7068, d, 1, "percent") == "sign"
    assert classify_failure(ok("Answer: 157"), 15.7068, d, 1, "percent") == "decimal_dropped"
    assert classify_failure(ok("Answer: 16.4"), 15.7068, d, 1, "percent") == "other"
    assert classify_failure(ok("Answer: 15.8"), 15.7068, d, 1, "percent") == "near_miss"
    assert classify_failure(ok("no answer"), 15.7068, d, 1, "percent") == "format"
    assert classify_failure(ok("cut off mid-"), 15.7068, d, 1, "percent",
                            truncated=True) == "truncated"


def test_rounding_needs_the_unrounded_value_in_the_completion():
    d = {"wrong_operation": [2.869318]}
    text = "ratio = 2.954\nAnswer: 2.9"
    # The model computed 2.954 and truncated it: rounding, even though a
    # stored wrong answer also rounds to 2.9.
    assert classify_failure(extract_answer(text), 2.954, d, 1, "percent", text=text) == "rounding"
    # Without that evidence, the stored wrong answer wins.
    assert classify_failure(extract_answer("Answer: 2.9"), 2.954, d, 1, "percent") \
        == "wrong_operation"
    # A slip whose own intermediate rounds to what was written is not rounding.
    slip = "growth = 23.75\nAnswer: 23.8"
    assert classify_failure(extract_answer(slip), 23.887, {}, 1, "percent", text=slip) \
        == "near_miss"


def test_decimal_dropped_needs_the_gold_digits():
    ok = extract_answer
    assert classify_failure(ok("Answer: 1571"), 15.7068, {}, 1, "percent") == "decimal_dropped"
    # 3800 for a gold of 3.772 million is a rescaled 3.8, not dropped decimals.
    assert classify_failure(ok("Answer: 3800"), 3.772, {}, 3, "value") != "decimal_dropped"
    # An integer gold has no decimal point to drop.
    assert classify_failure(ok("Answer: 1230"), 12, {}, 0, "value") != "decimal_dropped"


def test_score_running_example():
    s = score("...\nAnswer: 15.7", 15.7068, 15.7, 1, "percent")
    assert s["relaxed"] and s["strict"] and s["failure"] is None and s["old_band"]
    s = score("...\nAnswer: 0.157", 15.7068, 15.7, 1, "percent")
    assert s["relaxed"] and not s["strict"]


@pytest.mark.parametrize("pred", ["15.7 or 0.157", "15.7, 15.8", "15.7 (approximately 16)"])
def test_hedges_never_pay(pred):
    assert not score(f"Answer: {pred}", 15.7068, 15.7, 1, "percent")["relaxed"]


@pytest.mark.parametrize("digits", [308, 310, 400])
@pytest.mark.parametrize("decimals,unit", [(1, "percent"), (0, "value"), (None, "value")])
def test_huge_numbers_never_crash(digits, decimals, unit):
    s = score("Answer: 1" + "0" * digits, 15.7068, 15.7, decimals, unit, {"scale": [1.0]})
    assert not s["relaxed"] and s["failure"] == "other" and s["pred"] is None


def test_final_answer_heading_reads_the_next_line():
    assert extract_answer("**Final Answer:**\n\nAnswer: -0.8").value == -0.8
    assert extract_answer("**Final Answer:**\n\n15.7").value == 15.7
    assert extract_answer("**Answer:**\n15.7").value == 15.7
    assert extract_answer("**Final Answer:** 15.7").value == 15.7


@pytest.mark.parametrize("text", ["Answer: (-15.7)", "Answer: (\u221215.7)", "Answer: -(15.7)",
                                  "Answer: +(15.7)", "Answer: -(15.7%)", "Answer: (-15.7%)",
                                  "Answer: -(15.7 million)", "Answer: (15.7 million)"])
def test_ambiguous_signs_are_refused(text):
    # Each of these once parsed with a silently wrong sign, which the reward
    # would pay for whenever the gold had the other sign.
    assert extract_answer(text).status == "unparseable"


@pytest.mark.parametrize("text", ["Answer: -\\$15.7", "Answer: \u2212\\$15.7", "Answer: -USD 15.7",
                                  "Answer: -US$15.7", "Answer: $-\\text{15.7}$", "Answer: $-\\ 15.7$",
                                  "Answer: \\(-\\mathbf{15.7}\\)", "Answer: \u207b15.7",
                                  "Answer: ( 15.7 )", "Answer: \\boxed{-\\$15.7}", "Answer: $-15.7$", "Answer: \\( -15.7 \\)",
                                  "Answer: -15.7\\%", "Answer: (15.7%)", "Answer: (15.7)%"])
def test_minus_survives_currency_latex_and_percent(text):
    assert extract_answer(text).value == -15.7


def test_latex_delimiters_are_not_parentheses():
    assert extract_answer("Answer: \\(15.7\\)").value == 15.7
    assert extract_answer("Answer: 1\\,234").value == 1234


@pytest.mark.parametrize("text", ["**Final Answer:**\n---\nAnswer: 15.7",
                                  "### Final Answer:\n$$\n\\boxed{15.7}\n$$\nAnswer: 15.7",
                                  "**Final Answer:**\n\\[\n\\boxed{15.7}\n\\]"])
def test_heading_steps_over_separators_and_delimiters(text):
    assert extract_answer(text).value == 15.7


def test_rounding_evidence_uses_fraction_form_only_for_percents():
    text = "cash ratio = 0.0375\nAnswer: 3.7"
    d = {"wrong_cell": [3.7]}
    assert classify_failure(extract_answer(text), 3.772, d, 1, "value", text=text) == "wrong_cell"


def test_decimal_dropped_rejects_rounded_and_padded_forms():
    ok = extract_answer
    assert classify_failure(ok("Answer: 0"), 0.04, {}, 2, "value") != "decimal_dropped"
    assert classify_failure(ok("Answer: 1"), 0.06, {}, 2, "value") != "decimal_dropped"
    assert classify_failure(ok("Answer: 15000"), 1.5, {}, 2, "value") != "decimal_dropped"
    assert classify_failure(ok("Answer: 157"), 15.7068, {}, 1, "percent") == "decimal_dropped"


def test_old_band_is_exactly_the_v1_band():
    # 0.74 and 0.66 both round to 0.7, so relaxed pays; the v1 band did not.
    assert relaxed_match(0.74, 0.66, 1, "value")
    assert not old_band_match(0.74, 0.66, 1, "value")  # 0.08 > max(0.0066, 0.05)


def test_fraction_route_is_exact_at_halves():
    # Binary 0.0515 * 100 = 5.1499999999999995 rounded to 5.1.
    assert relaxed_match(0.0515, 5.15, 1, "percent")
    assert relaxed_match(0.0045, 0.5, 1, "percent")


@pytest.mark.parametrize("text", [
    "Answer: - $ 15.7",            # dash, space, number: a separator or a bullet, not clearly a minus
    "**Answer:** \u2014 15.7%",    # an em dash used as a separator
    "Answer: -( 15.7 )",
    "Answer: \u00b115.7",
    "Answer: 15.7% decrease",      # a positive number that says it went down
    "Answer: 15.7 - rounded",
])
def test_ambiguous_forms_fail_closed(text):
    assert extract_answer(text).status == "unparseable"


def test_consistent_direction_words_are_fine():
    assert extract_answer("Answer: -15.7 (a decrease)").value == -15.7
    assert extract_answer("Answer: year-over-year growth of 15.7").value == 15.7


def test_bullet_under_heading_is_a_list_marker_not_a_minus():
    assert extract_answer("**Final Answer:**\n- 57.9%").value == 57.9


def test_heading_value_and_answer_line_must_agree():
    assert extract_answer("**Final Answer:**\n\\boxed{15.8}\n\nAnswer: 15.7").status \
        == "multiple_answers"
    assert extract_answer("Answer:\n15.7\n...\nAnswer: 15.8").status == "multiple_answers"
    assert extract_answer("### Final Answer:\nAnswer: 15.7").value == 15.7


def test_heading_does_not_read_numbers_from_prose():
    assert extract_answer("**Final Answer:**\n(Rounded to 1 decimal place)\n").status != "ok"
    assert extract_answer("**Final Answer:**\nFrom Step 2 the result is\nAnswer: 15.7").value == 15.7
    assert extract_answer("**Final Answer:**\n15.7 million").value == 15.7


def test_percent_sign_rules_out_the_fraction_reading():
    assert not score("Answer: 0.157%", 15.7068, 15.7, 1, "percent")["relaxed"]
    assert score("Answer: 0.157", 15.7068, 15.7, 1, "percent")["relaxed"]
    assert score("Answer: 15.7%", 15.7068, 15.7, 1, "percent")["strict"]


def test_latex_thousands_separator():
    assert extract_answer("Answer: 1{,}234.5").value == 1234.5


def test_many_empty_answer_lines_are_fast():
    import time
    t0 = time.perf_counter()
    extract_answer("Answer:\n" * 2000 + "Answer: 15.7")
    assert time.perf_counter() - t0 < 0.5
