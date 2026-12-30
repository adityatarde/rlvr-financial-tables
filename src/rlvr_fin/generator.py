"""Synthetic financial tables and questions with exactly known answers.

How one item is made:

1. Simulate a company's financials for 2 to 4 fiscal years (make_financials).
   Every number shown is a whole number of USD thousands. Every derived figure
   (gross profit, operating income, totals) is computed from the shown numbers,
   so the accounting identities hold exactly in the rendered table.
2. Pick a question family (lookup, percent change, margin, ratio, ...) and fill
   one of its phrasings (templates).
3. Compute the answer with exact rational arithmetic (fractions.Fraction), so
   the answer key has no floating-point error. Only CAGR needs a root and uses
   floats.
4. Compute the systematic wrong answers too (the distractors): the right
   operation on the wrong row or year, the wrong operation on the right rows,
   the right value at the wrong scale, the wrong sign. Evaluation uses them to
   label failures automatically.
5. Reject the item if any distractor would earn the reward, or if the answer
   rounds to zero. A question whose wrong method gives the right answer at the
   requested precision cannot tell the two apart, and GRPO would be paid for
   the wrong method (this was 7.7% of training items before the check).
   What this rule removes, by construction: most small changes (|percent
   change| below about 3-4%; the midpoint formula and dividing by the new
   value converge on the right answer there) and CAGRs below about 3-4% in
   magnitude, because
   there the plausible wrong methods (simple averaging, continuous
   compounding, dividing by the new value) round to the same answer as the
   right one. The test sets do not measure those regimes.

How the splits differ (SPLITS at the bottom):

- val, test_id: new tables from the training distribution.
- test_template: phrasings and line-item labels that never appear in training.
- test_range: revenues 1,000x larger than in training (7 to 9 digit revenues,
  against 4 to 6 in training; small line items can still overlap the training
  range).
- test_type: two question families never trained on. CAGR uses an operation
  absent from training (a fractional power). The percentage-point change in a
  margin combines two trained operations in a new way. All four phrasings of
  each are used, since no phrasing of these families appears in training.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from fractions import Fraction

from rlvr_fin.scoring import relaxed_match, round_half_up

# ---------------------------------------------------------------------------
# Line items and their labels. "train" labels may appear in any split;
# "heldout" labels appear only in test_template.
# ---------------------------------------------------------------------------

LABELS: dict[str, dict[str, list[str]]] = {
    # income statement
    "revenue": {"train": ["Revenue", "Total revenue"], "heldout": ["Net sales"]},
    "cogs": {"train": ["Cost of revenue", "Cost of sales"], "heldout": ["Cost of goods sold"]},
    # Not "Gross margin": that usually names a percentage, which would make
    # questions such as "gross margin as a percentage of revenue" ambiguous.
    "gross_profit": {"train": ["Gross profit"], "heldout": ["Gross income"]},
    "rnd": {"train": ["Research and development"], "heldout": ["R&D expense"]},
    "sga": {"train": ["Selling, general and administrative"], "heldout": ["SG&A expense"]},
    "operating_income": {"train": ["Operating income"], "heldout": ["Income from operations"]},
    "interest": {"train": ["Interest expense"], "heldout": ["Interest expense, net"]},
    "pretax": {"train": ["Income before income taxes"], "heldout": ["Pre-tax income"]},
    "tax": {"train": ["Provision for income taxes"], "heldout": ["Income tax expense"]},
    "net_income": {"train": ["Net income"], "heldout": ["Net earnings"]},
    # balance sheet
    "cash": {"train": ["Cash and cash equivalents"], "heldout": ["Cash"]},
    "receivables": {"train": ["Accounts receivable"], "heldout": ["Trade receivables"]},
    "inventory": {"train": ["Inventory"], "heldout": ["Inventories"]},
    "current_assets": {"train": ["Total current assets"], "heldout": ["Current assets, total"]},
    "ppe": {"train": ["Property and equipment, net"], "heldout": ["PP&E, net"]},
    "other_assets": {"train": ["Other assets"], "heldout": ["Other non-current assets"]},
    "total_assets": {"train": ["Total assets"], "heldout": ["Assets, total"]},
    "payables": {"train": ["Accounts payable"], "heldout": ["Trade payables"]},
    "accrued": {"train": ["Accrued liabilities"], "heldout": ["Accrued expenses"]},
    "short_term_debt": {"train": ["Short-term debt"], "heldout": ["Current portion of debt"]},
    "current_liabilities": {"train": ["Total current liabilities"],
                            "heldout": ["Current liabilities, total"]},
    "long_term_debt": {"train": ["Long-term debt"], "heldout": ["Long-term borrowings"]},
    "total_liabilities": {"train": ["Total liabilities"], "heldout": ["Liabilities, total"]},
    "equity": {"train": ["Total shareholders' equity"], "heldout": ["Stockholders' equity"]},
}

INCOME_ROWS = ["revenue", "cogs", "gross_profit", "rnd", "sga", "operating_income",
               "interest", "pretax", "tax", "net_income"]
BALANCE_ROWS = ["cash", "receivables", "inventory", "current_assets", "ppe", "other_assets",
                "total_assets", "payables", "accrued", "short_term_debt",
                "current_liabilities", "long_term_debt", "total_liabilities", "equity"]
DERIVED_INCOME = ["gross_profit", "operating_income", "pretax"]

# ---------------------------------------------------------------------------
# Question phrasings. For the training families, the last template is held
# out: it appears only in test_template. The held-out families (test_type only)
# use all four. {f} is the requested answer format.
# ---------------------------------------------------------------------------

TEMPLATES: dict[str, list[str]] = {
    "lookup": [
        "What was {item} in {y}? {f}",
        "Report {item} for {y}. {f}",
        "How much was {item} in {y}? {f}",
        "From the table, give the {y} figure for {item}. {f}",
    ],
    "change": [
        "By how much did {item} change from {y1} to {y2}? {f}",
        "What was the change in {item} between {y1} and {y2}? {f}",
        "Compute {item} in {y2} minus {item} in {y1}. {f}",
        # Not "how much higher or lower": that leaves the sign of the answer ambiguous.
        "Subtract the {y1} value of {item} from its {y2} value. {f}",
    ],
    "pct_change": [
        "By what percent did {item} change from {y1} to {y2}? {f}",
        "What was the percentage change in {item} between {y1} and {y2}? {f}",
        # Not "growth rate": over a span of several years that can also mean the
        # annualized rate (CAGR), which is a held-out question type.
        "Calculate the total percentage growth of {item} from {y1} to {y2}. {f}",
        "Relative to {y1}, by what percentage did {item} move in {y2}? {f}",
    ],
    "margin": [
        "What was the {name} margin in {y}? {f}",
        "Compute {item} as a percentage of {rev} in {y}. {f}",
        "In {y}, what share of {rev} was {item}? {f}",
        "Express {y} {item} relative to {rev}. {f}",
    ],
    "derived_pct_change": [
        "By what percent did {item} grow from {y1} to {y2}? {f}",
        "What was the percentage change in {item} between {y1} and {y2}? {f}",
        "Calculate the change in {item} from {y1} to {y2} in percent. {f}",
        "Relative to {y1}, how much did {item} move in {y2}, in percent? {f}",
    ],
    "ratio": [
        "What was the {name} at the end of {y}? {f}",
        "Compute the {name} for {y}. {f}",
        "Calculate the {name} as of {y}. {f}",
        "Using the {y} balance sheet, what is the {name}? {f}",
    ],
    "average": [
        "What was the average {item} over the years shown? {f}",
        "Compute the mean of {item} across all years in the table. {f}",
        "Across the periods shown, what was {item} on average? {f}",
        "Take the simple average of {item} over every year in the table. {f}",
    ],
    "share": [
        "In {y}, what percentage of {whole} was {part}? {f}",
        "What share of {whole} did {part} represent in {y}? {f}",
        "Express {part} as a percentage of {whole} for {y}. {f}",
        "For {y}, how large was {part} relative to {whole}? {f}",
    ],
    # held-out families (test_type only)
    "cagr": [
        "What was the compound annual growth rate of {item} from {y1} to {y2}? {f}",
        "Compute the CAGR of {item} between {y1} and {y2}. {f}",
        "At what constant annual rate did {item} grow from {y1} to {y2}? {f}",
        "Calculate the annualized growth of {item} over {y1} to {y2}. {f}",
    ],
    "margin_pp_change": [
        "By how many percentage points did the {name} margin change from {y1} to {y2}? {f}",
        "What was the change in {name} margin between {y1} and {y2}, "
        "in percentage points? {f}",
        "Compute the {name} margin in {y2} minus the {name} margin in {y1}. {f}",
        "How much did the {name} margin expand (positive) or contract (negative) "
        "from {y1} to {y2}? {f}",
    ],
}

TRAIN_FAMILIES = ["lookup", "change", "pct_change", "margin", "derived_pct_change", "ratio",
                  "average", "share"]
HELDOUT_FAMILIES = ["cagr", "margin_pp_change"]

FMT = {
    "pct1": "Answer as a percentage rounded to one decimal place.",
    "pp1": "Answer in percentage points rounded to one decimal place.",
    "thousands": "Answer in USD thousands.",
    "millions1": "Answer in USD millions rounded to one decimal place.",
    # Averages: two decimals, because a 4-year average at one decimal is an
    # exact rounding tie (x.25, x.75) whenever the sum is odd.
    "thousands2": "Answer in USD thousands rounded to two decimal places.",
    "ratio2": "Round to two decimal places.",
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Item:
    id: str
    split: str
    family: str
    template_id: str
    statement: str
    n_years: int
    n_steps: int
    table: str
    question: str
    answer: float          # exact value, before rounding
    answer_rounded: float  # rounded half-up at `decimals`
    decimals: int
    unit: str              # percent | value | ratio
    distractors: dict[str, list[float]] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SplitConfig:
    name: str
    size: int
    seed: int
    families: list[str]
    heldout_phrasing: bool = False   # use held-out templates and labels
    revenue_range: tuple[float, float] = (2_000, 200_000)


# ---------------------------------------------------------------------------
# Financials
# ---------------------------------------------------------------------------

def _loguniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def make_financials(rng: random.Random, n_years: int,
                    revenue_range: tuple[float, float]) -> dict[str, list[int]]:
    """One company, n_years of statements. All values are integers (USD thousands)."""
    rev0 = _loguniform(rng, *revenue_range)
    cogs_ratio = rng.uniform(0.35, 0.75)
    rnd_ratio = rng.uniform(0.03, 0.15)
    sga_ratio = rng.uniform(0.08, 0.25)
    # Interest expense is a meaningful, noisy share of revenue. When it was a
    # small near-constant share (0 to 3%), income before taxes was almost a
    # scaled copy of operating income, so answers that confused the two
    # coincided with the gold on 14-28% of operating-income items.
    int_ratio = rng.uniform(0.015, 0.05)
    tax_rate = rng.uniform(0.15, 0.28)

    f: dict[str, list[int]] = {k: [] for k in LABELS}
    rev = rev0
    for t in range(n_years):
        if t > 0:
            rev *= 1 + max(-0.3, min(0.5, rng.gauss(0.08, 0.12)))
        r = round(rev)
        cogs = round(r * cogs_ratio * rng.uniform(0.93, 1.07))
        rnd = round(r * rnd_ratio * rng.uniform(0.9, 1.1))
        sga = round(r * sga_ratio * rng.uniform(0.9, 1.1))
        interest = round(r * int_ratio * rng.uniform(0.5, 1.5))
        gp = r - cogs
        oi = gp - rnd - sga
        pretax = oi - interest
        # The effective tax rate varies by year, and a loss year books a tax
        # benefit. With one fixed rate and no benefit, tax, net income and
        # pretax income all had the same percent change, so questions about
        # them could not tell the rows apart and were rejected.
        tax = round(pretax * tax_rate * rng.uniform(0.85, 1.15))
        ni = pretax - tax

        cash = round(r * rng.uniform(0.05, 0.30))
        rec = round(r * rng.uniform(0.08, 0.20))
        inv = round(r * rng.uniform(0.03, 0.18))
        ca = cash + rec + inv
        ppe = round(r * rng.uniform(0.2, 0.9))
        oth = round(r * rng.uniform(0.05, 0.4))
        ta = ca + ppe + oth
        pay = round(r * rng.uniform(0.05, 0.15))
        acc = round(r * rng.uniform(0.03, 0.10))
        std = round(r * rng.uniform(0.0, 0.08))
        cl = pay + acc + std
        ltd = round(r * rng.uniform(0.05, 0.6))
        tl = cl + ltd
        eq = ta - tl

        for k, v in [("revenue", r), ("cogs", cogs), ("gross_profit", gp), ("rnd", rnd),
                     ("sga", sga), ("operating_income", oi), ("interest", interest),
                     ("pretax", pretax), ("tax", tax), ("net_income", ni), ("cash", cash),
                     ("receivables", rec), ("inventory", inv), ("current_assets", ca),
                     ("ppe", ppe), ("other_assets", oth), ("total_assets", ta),
                     ("payables", pay), ("accrued", acc), ("short_term_debt", std),
                     ("current_liabilities", cl), ("long_term_debt", ltd),
                     ("total_liabilities", tl), ("equity", eq)]:
            f[k].append(v)
    return f


def _fmt_int(v: int) -> str:
    """Financial convention: negatives in parentheses."""
    return f"({abs(v):,})" if v < 0 else f"{v:,}"


def render_table(title: str, rows: list[str], labels: dict[str, str],
                 fin: dict[str, list[int]], years: list[str]) -> str:
    width = max(len(labels[r]) for r in rows) + 2
    cells = {r: [_fmt_int(v) for v in fin[r]] for r in rows}
    col = max(max(len(c) for r in rows for c in cells[r]), max(len(y) for y in years)) + 2
    lines = [f"{title} (USD thousands)", " " * width + "".join(y.rjust(col) for y in years)]
    for r in rows:
        lines.append(labels[r].ljust(width) + "".join(c.rjust(col) for c in cells[r]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Question families. Each returns a dict with the question's fields, or None if
# this company's numbers make the question ill-posed (for example, a percent
# change from a negative base). The caller then tries again.
# ---------------------------------------------------------------------------

def _pct(new: Fraction, old: Fraction) -> Fraction:
    return (new - old) / old * 100


def _q(name: str, labels: dict[str, str]) -> str:
    """The name of a line item as used inside a question sentence."""
    lab = labels[name]
    return lab if lab.isupper() or "&" in lab else lab[0].lower() + lab[1:]


def fam_lookup(rng, fin, years, labels, statement_rows, scale=1.0):
    item = rng.choice([r for r in statement_rows])
    t = rng.randrange(len(years))
    v = Fraction(fin[item][t])
    # Ask in millions only for figures of at least 1 million: a few thousand
    # dollars "in USD millions" rounds to 0.0 and tests nothing. The threshold
    # scales with the split's revenue range (scale = 1 in training, 1,000 in
    # test_range), so the share of conversion questions is the same in every
    # split. A fixed threshold made nearly every test_range value eligible:
    # 38% of its change questions needed a conversion against 10% in training.
    convert = rng.random() < 0.35 and abs(v) >= 1000 * scale
    others = [Fraction(fin[item][s]) for s in range(len(years)) if s != t]
    others += [Fraction(fin[r][t]) for r in statement_rows if r != item]
    if convert:
        return dict(vars=dict(item=_q(item, labels), y=years[t]), fmt="millions1",
                    value=v / 1000, decimals=1, unit="value", steps=2,
                    distractors={"wrong_cell": [o / 1000 for o in others],
                                 "scale": [v, v / 1_000_000], "sign": [-v / 1000]})
    return dict(vars=dict(item=_q(item, labels), y=years[t]), fmt="thousands",
                value=v, decimals=0, unit="value", steps=1,
                distractors={"wrong_cell": others, "scale": [v * 1000, v / 1000],
                             "sign": [-v]})


def _two_years(rng, years):
    a, b = sorted(rng.sample(range(len(years)), 2))
    return a, b


def fam_change(rng, fin, years, labels, statement_rows, scale=1.0):
    item = rng.choice(statement_rows)
    a, b = _two_years(rng, years)
    va, vb = Fraction(fin[item][a]), Fraction(fin[item][b])
    d = vb - va
    others = [Fraction(fin[r][b] - fin[r][a]) for r in statement_rows if r != item]
    convert = rng.random() < 0.35 and abs(d) >= 1000 * scale  # see fam_lookup
    k = Fraction(1, 1000) if convert else Fraction(1)
    return dict(vars=dict(item=_q(item, labels), y1=years[a], y2=years[b]),
                fmt="millions1" if convert else "thousands",
                value=d * k, decimals=1 if convert else 0, unit="value",
                steps=2 if convert else 1,
                distractors={"wrong_cell": [o * k for o in others],
                             "wrong_operation": [(va + vb) * k, _pct(vb, va)] if va else
                             [(va + vb) * k],
                             "sign": [-d * k],
                             "scale": [d, d / 1_000_000] if convert else [d * 1000, d / 1000]})


def fam_pct_change(rng, fin, years, labels, statement_rows):
    item = rng.choice(statement_rows)
    a, b = _two_years(rng, years)
    va, vb = Fraction(fin[item][a]), Fraction(fin[item][b])
    # Both values positive: a percent change across a sign change (a provision
    # of 113 becoming a benefit of (21), "-118.6%") is not meaningful.
    if va <= 0 or vb <= 0 or vb == va:
        return None
    wrong_cell = [_pct(Fraction(fin[r][b]), Fraction(fin[r][a]))
                  for r in statement_rows if r != item and fin[r][a] > 0]
    wrong_cell += [_pct(Fraction(fin[item][j]), Fraction(fin[item][i]))
                   for i in range(len(years)) for j in range(len(years))
                   if i != j and (i, j) != (a, b) and fin[item][i] > 0]
    # Difference, ratio, dividing by the new value, and the midpoint formula.
    wrong_op = [vb - va, vb / va * 100, (vb - va) / vb * 100, _midpoint_pct(vb, va)]
    wrong_op += _yearly_shortcuts(fin[item], a, b)
    return dict(vars=dict(item=_q(item, labels), y1=years[a], y2=years[b]), fmt="pct1",
                value=_pct(vb, va), decimals=1, unit="percent", steps=2,
                distractors={"wrong_cell": wrong_cell, "wrong_operation": wrong_op,
                             "sign": [-_pct(vb, va)]})


MARGIN_NAMES = {"gross_profit": "gross", "operating_income": "operating", "net_income": "net"}

# A common conceptual mistake: treating a neighbouring line item as this one.
# The base model often uses income before taxes as operating income (forgetting
# that interest expense is not an operating cost). Answers built on the
# neighbour are labelled wrong_cell.
CONFUSABLE = {"operating_income": ["pretax"], "gross_profit": ["operating_income"],
              "net_income": ["pretax"]}


def _midpoint_pct(new: Fraction, old: Fraction) -> Fraction:
    """The midpoint ("arc") percent change, a real formula but not the one asked."""
    return (new - old) / ((new + old) / 2) * 100


def _yearly_shortcuts(series: list[int], a: int, b: int) -> list[Fraction]:
    """Over a span of two or more years: the sum of the year-by-year percent
    changes, and their mean. Both are plausible wrong answers for the total
    change."""
    if b - a < 2 or any(series[t] <= 0 for t in range(a, b)):
        return []
    yearly = [_pct(Fraction(series[t + 1]), Fraction(series[t])) for t in range(a, b)]
    return [sum(yearly), sum(yearly) / len(yearly)]


def _forgot_one_expense(fin, item, t) -> list[Fraction]:
    """Operating income computed from gross profit minus only one of R&D and
    SG&A: a slip that is only possible when the operating income row is hidden
    and has to be rebuilt."""
    if item != "operating_income":
        return []
    gp = Fraction(fin["gross_profit"][t])
    return [gp - fin["rnd"][t], gp - fin["sga"][t]]


def fam_margin(rng, fin, years, labels, statement_rows):
    item = rng.choice(list(MARGIN_NAMES))
    t = rng.randrange(len(years))
    rev = Fraction(fin["revenue"][t])
    v = Fraction(fin[item][t]) / rev * 100
    derived_hidden = item in DERIVED_INCOME and item not in statement_rows
    others = [Fraction(fin[o][t]) / rev * 100 for o in MARGIN_NAMES if o != item]
    others += [Fraction(fin[item][s]) / Fraction(fin["revenue"][s]) * 100
               for s in range(len(years)) if s != t]
    others.append(Fraction(fin["cogs"][t]) / rev * 100)
    others += [Fraction(fin[c][t]) / rev * 100 for c in CONFUSABLE[item]]
    if derived_hidden:
        others += [x / rev * 100 for x in _forgot_one_expense(fin, item, t)]
    # This year's profit over another year's revenue.
    others += [Fraction(fin[item][t]) / Fraction(fin["revenue"][s]) * 100
               for s in range(len(years)) if s != t]
    wrong_op = [rev / Fraction(fin[item][t]) * 100] if fin[item][t] else []
    return dict(vars=dict(item=_q(item, labels), name=MARGIN_NAMES[item],
                          rev=_q("revenue", labels), y=years[t]),
                fmt="pct1", value=v, decimals=1, unit="percent",
                steps=3 if derived_hidden else 2,
                distractors={"wrong_cell": others, "wrong_operation": wrong_op,
                             "sign": [-v]})


def fam_derived_pct_change(rng, fin, years, labels, statement_rows):
    item = rng.choice(["gross_profit", "operating_income"])
    if item in statement_rows:
        return None  # the caller hides the derived row; see make_item
    a, b = _two_years(rng, years)
    va, vb = Fraction(fin[item][a]), Fraction(fin[item][b])
    if va <= 0 or vb <= 0 or vb == va:  # see fam_pct_change
        return None
    wrong_cell = [_pct(Fraction(fin[r][b]), Fraction(fin[r][a]))
                  for r in ["revenue", "cogs", "net_income"] + CONFUSABLE[item]
                  if fin[r][a] > 0]
    wrong_cell += [_pct(xb, xa) for xa, xb in zip(_forgot_one_expense(fin, item, a),
                                                    _forgot_one_expense(fin, item, b))
                   if xa > 0]
    if item == "operating_income" and fin["gross_profit"][a] > 0:
        # Forgetting both operating expenses: the gross-profit change.
        wrong_cell.append(_pct(Fraction(fin["gross_profit"][b]), Fraction(fin["gross_profit"][a])))
    return dict(vars=dict(item=_q(item, labels), y1=years[a], y2=years[b]), fmt="pct1",
                value=_pct(vb, va), decimals=1, unit="percent",
                steps=4 if item == "operating_income" else 3,
                distractors={"wrong_cell": wrong_cell,
                             "wrong_operation": [vb - va, (vb - va) / vb * 100,
                                                 _midpoint_pct(vb, va)]
                             + _yearly_shortcuts(fin[item], a, b),
                             "sign": [-_pct(vb, va)]})


def fam_ratio(rng, fin, years, labels, statement_rows):
    t = rng.randrange(len(years))
    g = {k: Fraction(v[t]) for k, v in fin.items()}
    kind = rng.choice(["current", "debt_to_equity"])
    if kind == "current":
        if g["current_liabilities"] <= 0:
            return None
        v = g["current_assets"] / g["current_liabilities"]
        wrong_cell = [g["total_assets"] / g["total_liabilities"],
                      g["cash"] / g["current_liabilities"],
                      g["current_assets"] / g["total_liabilities"]]
        wrong_op = [g["current_liabilities"] / g["current_assets"],
                    g["current_assets"] - g["current_liabilities"]]
        name = (f"current ratio ({_q('current_assets', labels)} divided by "
                f"{_q('current_liabilities', labels)})")
        steps = 2
    else:
        if g["equity"] <= 0:
            return None
        debt = g["short_term_debt"] + g["long_term_debt"]
        v = debt / g["equity"]
        wrong_cell = [g["long_term_debt"] / g["equity"], g["total_liabilities"] / g["equity"],
                      debt / g["total_assets"]]
        wrong_op = [g["equity"] / debt] if debt else []
        name = (f"debt-to-equity ratio ({_q('short_term_debt', labels)} plus "
                f"{_q('long_term_debt', labels)}, divided by {_q('equity', labels)})")
        steps = 3
    wrong_cell += [Fraction(fin["current_assets"][s]) / Fraction(fin["current_liabilities"][s])
                   for s in range(len(years)) if s != t and kind == "current"]
    return dict(vars=dict(name=name, y=years[t]), fmt="ratio2", value=v, decimals=2,
                unit="ratio", steps=steps,
                distractors={"wrong_cell": wrong_cell, "wrong_operation": wrong_op,
                             "scale": [v * 100]})


def fam_average(rng, fin, years, labels, statement_rows):
    item = rng.choice(statement_rows)
    vals = [Fraction(v) for v in fin[item]]
    v = sum(vals) / len(vals)
    others = [sum(Fraction(x) for x in fin[r]) / len(years) for r in statement_rows if r != item]
    return dict(vars=dict(item=_q(item, labels)), fmt="thousands2", value=v, decimals=2,
                unit="value", steps=2,
                distractors={"wrong_cell": others,
                             # first-and-last average is the average itself for 2 years
                             "wrong_operation": [sum(vals), sum(vals) / (len(vals) - 1)]
                             + ([(vals[0] + vals[-1]) / 2] if len(vals) > 2 else [])})


def fam_share(rng, fin, years, labels, statement_rows):
    t = rng.randrange(len(years))
    g = {k: Fraction(v[t]) for k, v in fin.items()}
    if "rnd" in statement_rows:
        part, other = rng.choice([("rnd", "sga"), ("sga", "rnd")])
        whole_val = g[part] + g[other]
        whole = (f"total operating expenses ({_q('rnd', labels)} plus "
                 f"{_q('sga', labels)})")
        steps = 3
        wrong_cell = [g[other] / whole_val * 100, g[part] / g["revenue"] * 100]
    else:
        part = rng.choice(["cash", "receivables", "inventory"])
        whole_val = g["current_assets"]
        whole = _q("current_assets", labels)
        steps = 2
        wrong_cell = [g[p] / whole_val * 100 for p in ["cash", "receivables", "inventory"]
                      if p != part] + [g[part] / g["total_assets"] * 100]
    if whole_val <= 0 or g[part] <= 0:
        return None
    v = g[part] / whole_val * 100
    return dict(vars=dict(part=_q(part, labels), whole=whole, y=years[t]), fmt="pct1",
                value=v, decimals=1, unit="percent", steps=steps,
                distractors={"wrong_cell": wrong_cell,
                             "wrong_operation": [whole_val / g[part] * 100]})


def fam_cagr(rng, fin, years, labels, statement_rows):
    if len(years) < 3:
        return None
    item = rng.choice(["revenue", "net_income"]) if "net_income" in statement_rows else "revenue"
    a, b = 0, len(years) - 1
    va, vb = fin[item][a], fin[item][b]
    if va <= 0 or vb <= 0 or va == vb:
        return None
    periods = b - a
    v = ((vb / va) ** (1 / periods) - 1) * 100
    total = (vb - va) / va * 100
    yearly = [(fin[item][i + 1] - fin[item][i]) / fin[item][i] * 100
              for i in range(a, b) if fin[item][i] > 0]
    return dict(vars=dict(item=_q(item, labels), y1=years[a], y2=years[b]), fmt="pct1",
                value=v, decimals=1, unit="percent", steps=3,
                distractors={"wrong_operation": [total, total / periods,
                                                 ((vb / va) ** (1 / (periods + 1)) - 1) * 100,
                                                 math.log(vb / va) / periods * 100]
                             + ([sum(yearly) / len(yearly)] if yearly else []),
                             "sign": [-v]})


def fam_margin_pp_change(rng, fin, years, labels, statement_rows):
    item = rng.choice(["gross_profit", "operating_income"])
    a, b = _two_years(rng, years)
    m = [Fraction(fin[item][t]) / Fraction(fin["revenue"][t]) * 100 for t in (a, b)]
    v = m[1] - m[0]
    if v == 0:
        return None
    # The change in every other margin is a wrong-row answer.
    wrong_cell = []
    for other in ["gross_profit", "operating_income", "pretax", "net_income"]:
        if other != item:
            mo = [Fraction(fin[other][t]) / Fraction(fin["revenue"][t]) * 100 for t in (a, b)]
            wrong_cell.append(mo[1] - mo[0])
    if item not in statement_rows:  # operating income rebuilt with one expense missing
        fa, fb = _forgot_one_expense(fin, item, a), _forgot_one_expense(fin, item, b)
        wrong_cell += [xb / Fraction(fin["revenue"][b]) * 100 - xa / Fraction(fin["revenue"][a]) * 100
                       for xa, xb in zip(fa, fb)]
    wrong_op = [m[1], m[0]]
    # The change in profit divided by revenue, instead of the change in margin.
    dx = Fraction(fin[item][b] - fin[item][a])
    ra, rb = Fraction(fin["revenue"][a]), Fraction(fin["revenue"][b])
    wrong_op += [dx / ra * 100, dx / rb * 100, dx / ((ra + rb) / 2) * 100]
    if m[0] != 0:
        wrong_op.append((m[1] - m[0]) / m[0] * 100)
    if fin[item][a] > 0:
        wrong_op.append(_pct(Fraction(fin[item][b]), Fraction(fin[item][a])))
    return dict(vars=dict(name=MARGIN_NAMES[item], y1=years[a], y2=years[b]), fmt="pp1",
                value=v, decimals=1, unit="value",
                steps=5 if item == "operating_income" else 4,
                distractors={"wrong_cell": wrong_cell, "wrong_operation": wrong_op,
                             "sign": [-v]})


FAMILIES = {
    "lookup": fam_lookup, "change": fam_change, "pct_change": fam_pct_change,
    "margin": fam_margin, "derived_pct_change": fam_derived_pct_change, "ratio": fam_ratio,
    "average": fam_average, "share": fam_share, "cagr": fam_cagr,
    "margin_pp_change": fam_margin_pp_change,
}
BALANCE_FAMILIES = {"ratio"}
SCALED_FAMILIES = {"lookup", "change"}  # whose unit conversion depends on magnitude


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _near_rounding_tie(x: float, decimals: int) -> bool:
    """True if x sits so close to a rounding boundary (e.g. 15.75 at 1 decimal)
    that a tiny arithmetic difference flips the rounded answer. Such items are
    skipped: their gold answer is ambiguous."""
    scaled = abs(x) * 10**decimals
    return abs((scaled - math.floor(scaled)) - 0.5) < 1e-3


def _to_float(v) -> float:
    return float(v) if not isinstance(v, Fraction) else float(Decimal(v.numerator) /
                                                              Decimal(v.denominator))


def make_item(rng: random.Random, cfg: SplitConfig, index: int,
              family: str | None = None) -> Item | None:
    family = family or rng.choice(cfg.families)
    n_years = rng.choice([3, 4]) if family == "cagr" else rng.choice([2, 3, 4])
    fin = make_financials(rng, n_years, cfg.revenue_range)
    first = rng.randint(2016, 2026 - n_years)
    years = [f"FY{first + i}" for i in range(n_years)]
    pool = "heldout" if cfg.heldout_phrasing else "train"
    labels = {k: rng.choice(v[pool]) for k, v in LABELS.items()}

    if family in BALANCE_FAMILIES or (family == "share" and rng.random() < 0.5):
        statement, title, rows = "balance_sheet", "Balance sheet", list(BALANCE_ROWS)
    else:
        statement, title = "income_statement", "Income statement"
        rows = list(INCOME_ROWS)
        # Hide derived rows (each with probability 0.5, always for the family that
        # is about them) so that some questions need the derived figure computed.
        hide = {r for r in DERIVED_INCOME if rng.random() < 0.5}
        if family == "derived_pct_change":
            hide |= {"gross_profit", "operating_income"}
        rows = [r for r in rows if r not in hide]

    extra = {"scale": cfg.revenue_range[0] / 2_000} if family in SCALED_FAMILIES else {}
    spec = FAMILIES[family](rng, fin, years, labels, rows, **extra)
    if spec is None:
        return None
    value = _to_float(spec["value"])
    if not math.isfinite(value) or _near_rounding_tie(value, spec["decimals"]):
        return None

    decimals, unit = spec["decimals"], spec["unit"]
    gold_rounded = round_half_up(value, decimals)
    if gold_rounded == 0:
        return None  # any small number of either sign would be correct

    # Separability: if a known wrong answer would earn the reward, the item
    # cannot distinguish the wrong method from the right one. Reject it.
    distractors = {}
    for cat, vals in spec["distractors"].items():
        keep = []
        for v in vals:
            fv = _to_float(v)
            if not math.isfinite(fv):
                continue
            if relaxed_match(fv, value, decimals, unit):
                return None
            keep.append(round(fv, 6))
        if keep:
            distractors[cat] = keep

    templates = TEMPLATES[family]
    if family in HELDOUT_FAMILIES:
        t_index = rng.randrange(len(templates))
    elif cfg.heldout_phrasing:
        t_index = len(templates) - 1
    else:
        t_index = rng.randrange(len(templates) - 1)
    question = templates[t_index].format(f=FMT[spec["fmt"]], **spec["vars"])
    table = render_table(title, rows, labels, fin, years)

    digest = hashlib.sha1((table + "\n" + question).encode()).hexdigest()[:10]
    return Item(
        id=f"{cfg.name}-{index:05d}-{digest}", split=cfg.name, family=family,
        template_id=f"{family}/{t_index}", statement=statement, n_years=n_years,
        n_steps=spec["steps"], table=table, question=question, answer=round(value, 9),
        answer_rounded=gold_rounded, decimals=decimals, unit=unit,
        distractors=distractors,
        meta={"revenue_first_year": fin["revenue"][0], "hash": digest},
    )


def generate_split(cfg: SplitConfig, seen: set[str]) -> list[Item]:
    """`seen` holds the hashes of every item already generated in any split, so
    no table-and-question pair can appear in two splits."""
    rng = random.Random(cfg.seed)
    items: list[Item] = []
    while len(items) < cfg.size:
        # The family is drawn first and kept while its items are rejected, so
        # rejection rates (which differ by family) do not skew the family mix.
        family = rng.choice(cfg.families)
        for _ in range(200):
            item = make_item(rng, cfg, len(items), family)
            if item is not None and item.meta["hash"] not in seen:
                break
        else:
            raise RuntimeError(f"{cfg.name}: cannot generate a {family} item")
        seen.add(item.meta["hash"])
        items.append(item)
    return items


SPLITS = [
    # Evaluation splits are generated first, so training can never contain them.
    SplitConfig("val", 500, seed=11, families=TRAIN_FAMILIES),
    SplitConfig("test_id", 1000, seed=12, families=TRAIN_FAMILIES),
    SplitConfig("test_template", 1000, seed=13, families=TRAIN_FAMILIES, heldout_phrasing=True),
    SplitConfig("test_range", 1000, seed=14, families=TRAIN_FAMILIES,
                revenue_range=(2_000_000, 200_000_000)),
    SplitConfig("test_type", 1000, seed=15, families=HELDOUT_FAMILIES),
    SplitConfig("train", 5000, seed=10, families=TRAIN_FAMILIES),
]


def generate_all() -> dict[str, list[Item]]:
    seen: set[str] = set()
    return {cfg.name: generate_split(cfg, seen) for cfg in SPLITS}
