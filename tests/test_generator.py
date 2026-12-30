"""Invariants the generator must hold. If any of these breaks, the answer key or
the split boundaries are wrong, and every result built on them is too."""

import random
import re

import pytest

from rlvr_fin.generator import (
    HELDOUT_FAMILIES,
    LABELS,
    TEMPLATES,
    SplitConfig,
    TRAIN_FAMILIES,
    generate_split,
    make_financials,
)
from rlvr_fin.scoring import relaxed_match, round_half_up, score


def test_accounting_identities_hold():
    rng = random.Random(0)
    for _ in range(200):
        f = make_financials(rng, 4, (2_000, 200_000))
        for t in range(4):
            assert f["gross_profit"][t] == f["revenue"][t] - f["cogs"][t]
            assert f["operating_income"][t] == f["gross_profit"][t] - f["rnd"][t] - f["sga"][t]
            assert f["net_income"][t] == f["pretax"][t] - f["tax"][t]
            assert f["total_assets"][t] == f["current_liabilities"][t] + f["long_term_debt"][t] \
                + f["equity"][t]
            assert f["current_assets"][t] == f["cash"][t] + f["receivables"][t] \
                + f["inventory"][t]


@pytest.fixture(scope="module")
def splits():
    seen: set[str] = set()
    train = generate_split(SplitConfig("train", 600, 1, TRAIN_FAMILIES), seen)
    held = generate_split(SplitConfig("tt", 300, 2, TRAIN_FAMILIES, heldout_phrasing=True),
                          seen)
    types = generate_split(SplitConfig("ty", 300, 3, HELDOUT_FAMILIES), seen)
    return train, held, types


def test_gold_answer_scores_correct(splits):
    for item in splits[0] + splits[1] + splits[2]:
        text = f"Answer: {item.answer_rounded}"
        s = score(text, item.answer, item.answer_rounded, item.decimals, item.unit)
        assert s["relaxed"] and s["strict"], item.id


def test_no_distractor_earns_the_reward(splits):
    # Separability: a known wrong method must never score as correct. Before
    # this was enforced, 7.7% of training items paid out for a distractor.
    for item in splits[0] + splits[1] + splits[2]:
        for values in item.distractors.values():
            for v in values:
                assert not relaxed_match(v, item.answer, item.decimals, item.unit), item.id
                # round_half_up, not round(): round(0.25, 1) is 0.2 (half to even).
                assert round_half_up(v, item.decimals) != item.answer_rounded


def test_no_answer_rounds_to_zero(splits):
    for item in splits[0] + splits[1] + splits[2]:
        assert item.answer_rounded != 0, item.id


def test_operating_income_is_separable_from_pretax():
    # Interest must be large and noisy enough that pretax-based answers differ.
    rng = random.Random(0)
    for _ in range(300):
        f = make_financials(rng, 3, (2_000, 200_000))
        for t in range(3):
            assert f["interest"][t] >= 0.007 * f["revenue"][t] - 1


def test_no_overlap_between_splits(splits):
    a = {i.meta["hash"] for i in splits[0]}
    b = {i.meta["hash"] for i in splits[1]}
    assert not a & b


def test_heldout_labels_and_templates_never_in_train(splits):
    train = splits[0]
    heldout_labels = {lab for v in LABELS.values() for lab in v["heldout"]}
    train_text = "\n".join(i.table + "\n" + i.question for i in train)
    for lab in heldout_labels:
        # A row label is followed by at least two spaces of column padding, so
        # "Cash" does not match inside "Cash and cash equivalents".
        assert not re.search(rf"^{re.escape(lab)} {{2,}}", train_text, re.MULTILINE), lab
    for item in train:
        fam, idx = item.template_id.split("/")
        assert int(idx) < len(TEMPLATES[fam]) - 1
    for item in splits[1]:
        fam, idx = item.template_id.split("/")
        assert int(idx) == len(TEMPLATES[fam]) - 1
    # Ratio questions name their rows with the split's own labels.
    for item in splits[1]:
        if item.family == "ratio":
            assert "total current" not in item.question.lower(), item.question
            assert "shareholders' equity" not in item.question.lower(), item.question


def test_heldout_families_use_all_templates(splits):
    used = {i.template_id for i in splits[2]}
    for fam in HELDOUT_FAMILIES:
        assert {f"{fam}/{j}" for j in range(len(TEMPLATES[fam]))} <= used


def test_tax_moves_differently_from_pretax():
    # With one fixed rate, tax, net income and pretax had identical percent
    # changes, and the separability rule removed them from test_range.
    rng = random.Random(3)
    varying, wrong_sign = 0, 0
    for _ in range(300):
        f = make_financials(rng, 3, (2_000, 200_000))
        rates = {round(f["tax"][t] / f["pretax"][t], 3) for t in range(3) if f["pretax"][t] > 0}
        varying += len(rates) > 1
        wrong_sign += sum(f["tax"][t] * f["pretax"][t] < 0 for t in range(3))
    assert varying > 250
    assert wrong_sign == 0  # a loss year books a benefit, never a charge


def _family_items(name, n=300, seed=4, **cfg):
    from rlvr_fin.generator import make_item
    config = SplitConfig("probe", n, seed, [name], **cfg)
    rng = random.Random(seed)
    items = (make_item(rng, config, i, family=name) for i in range(n * 3))
    return [it for it in items if it is not None][:n]


def test_cagr_distractors_include_continuous_compounding():
    # total change, total / periods, the root over the wrong number of periods,
    # and the continuous-compounding rate ln(end/start) / periods
    for it in _family_items("cagr", 50):
        assert len(it.distractors["wrong_operation"]) >= 4, it.id


def test_margin_change_lists_every_other_margin():
    for it in _family_items("margin_pp_change", 50):
        assert len(it.distractors["wrong_cell"]) >= 3, it.id


def test_unit_conversion_share_matches_across_revenue_ranges():
    def share(**cfg):
        items = _family_items("change", 1500, seed=9, **cfg)
        return sum(it.decimals == 1 for it in items) / len(items)
    base, big = share(), share(revenue_range=(2_000_000, 200_000_000))
    assert abs(base - big) < 0.04, (base, big)


def test_percent_change_never_crosses_zero():
    for fam in ("pct_change", "derived_pct_change"):
        for it in _family_items(fam, 200):
            assert it.answer > -100, it.id
