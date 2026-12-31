"""Measure how often a wrong method that is NOT among the generator's
distractors would still earn the reward.

    uv run python scripts/audit_wrong_methods.py

The generator rejects any item where one of its listed wrong answers (the
distractors) earns the reward. That only covers the wrong methods someone
thought to list. Four review rounds each found a few more, at 1-5% of a family.
Rather than keep chasing them, this script checks a broader, fixed list of
further plausible wrong methods against every generated item and reports the
rate at which each one would be paid. The rates are the remaining measurement
slack, published instead of assumed to be zero.

To do that it needs each item's hidden financials and the choices its family
made (which row, which years). It regenerates all splits in memory with the
family functions wrapped, records both, and checks that the regenerated items
match data/generated exactly.

Two kinds of method are checked, and reported apart:

- wrong: a different calculation (quick ratio for current ratio, median for
  mean, profit over cost of revenue for a margin). If one of these earns the
  reward, the item cannot tell it from the right method: that is slack.
- approximation: the right calculation with an intermediate rounded (inputs
  rounded to 0.1 million, margins rounded before subtracting). Earning the
  reward here is correct whenever the rounding loses nothing at the requested
  precision, so a high rate is not slack. On large numbers (test_range) it is
  nearly always paid, because rounding a billion-dollar line to 0.1 million
  changes nothing.

Writes results/m2/residual_wrong_methods.csv.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

import rlvr_fin.generator as G
from rlvr_fin.scoring import relaxed_match

ROOT = Path(__file__).resolve().parents[1]


class Recorder:
    """Passes every call through to the real generator and logs the results, so
    the regenerated data is identical and the family's choices are known."""

    def __init__(self, rng):
        self.rng, self.log = rng, []

    def __getattr__(self, name):
        fn = getattr(self.rng, name)

        def call(*a, **k):
            out = fn(*a, **k)
            self.log.append((name, out))
            return out
        return call


CAPTURED: dict[str, tuple] = {}
_last: list = [None]


def _wrap(family, fn):
    def wrapped(rng, fin, years, labels, rows, **kw):
        rec = Recorder(rng)
        spec = fn(rec, fin, years, labels, rows, **kw)
        _last[0] = (family, fin, years, rows, rec.log)
        return spec
    return wrapped


def regenerate() -> dict[str, list]:
    for name in list(G.FAMILIES):
        G.FAMILIES[name] = _wrap(name, G.FAMILIES[name])
    original = G.make_item

    def make_item(rng, cfg, index, family=None):
        _last[0] = None
        item = original(rng, cfg, index, family)
        if item is not None:
            CAPTURED[item.id] = _last[0]
        return item
    G.make_item = make_item
    return G.generate_all()


def pct(new, old):
    return (F(new) - F(old)) / F(old) * 100


def first(log, name):
    return next(v for n, v in log if n == name)


APPROXIMATIONS = {"inputs rounded to 0.1 million first",
                  "margins rounded to 0.1 before subtracting"}


def methods(family, fin, years, rows, log):
    """Further wrong methods for one item: {name: value}. None of these is a
    distractor, so the generator never rejected an item for matching one."""
    out = {}
    n = len(years)
    if family in ("pct_change", "derived_pct_change"):
        item = first(log, "choice")
        a, b = sorted(first(log, "sample"))
        va, vb = fin[item][a], fin[item][b]
        out["log change ln(new/old)"] = math.log(vb / va) * 100
        out["new-value base, sign flipped"] = (va - vb) / vb * 100
        if b - a >= 2:
            out["annualised (CAGR) over the span"] = ((vb / va) ** (1 / (b - a)) - 1) * 100
        ra, rb = round(va / 1000, 1), round(vb / 1000, 1)
        if ra > 0:
            out["inputs rounded to 0.1 million first"] = pct(F(str(rb)), F(str(ra)))
    elif family == "margin":
        item = first(log, "choice")
        t = first(log, "randrange")
        x, rev = F(fin[item][t]), F(fin["revenue"][t])
        out["profit / cost of revenue"] = x / F(fin["cogs"][t]) * 100
        if item != "gross_profit" and fin["gross_profit"][t] > 0:
            out["profit / gross profit"] = x / F(fin["gross_profit"][t]) * 100
        out["complement (100 - margin)"] = 100 - x / rev * 100
        if item == "operating_income":
            out["operating income also minus interest and tax"] = F(fin["net_income"][t]) / rev * 100
    elif family == "ratio":
        t = first(log, "randrange")
        kind = first(log, "choice")
        g = {k: F(v[t]) for k, v in fin.items()}
        if kind == "current":
            out["quick ratio (without inventory)"] = (g["current_assets"] - g["inventory"]) \
                / g["current_liabilities"]
            out["current assets / (current liabilities + long-term debt)"] = \
                g["current_assets"] / (g["current_liabilities"] + g["long_term_debt"])
        else:
            debt = g["short_term_debt"] + g["long_term_debt"]
            out["debt / (debt + equity)"] = debt / (debt + g["equity"])
            out["short-term debt / equity"] = g["short_term_debt"] / g["equity"]
    elif family == "average":
        item = first(log, "choice")
        vals = [F(v) for v in fin[item]]
        if n > 2:
            out["median"] = statistics.median(vals)
            out["average without the first year"] = sum(vals[1:]) / (n - 1)
            out["average without the last year"] = sum(vals[:-1]) / (n - 1)
    elif family == "share":
        t = first(log, "randrange")
        part = first(log, "choice")
        part = part[0] if isinstance(part, tuple) else part
        g = {k: F(v[t]) for k, v in fin.items()}
        if part in ("rnd", "sga"):
            out["part / (cost of revenue + R&D + SG&A)"] = g[part] / (
                g["cogs"] + g["rnd"] + g["sga"]) * 100
            out["part / gross profit"] = g[part] / g["gross_profit"] * 100 \
                if g["gross_profit"] > 0 else None
        else:
            out["part / total liabilities and equity"] = g[part] / g["total_assets"] * 100 \
                if g["total_assets"] else None
            out["part / current liabilities"] = g[part] / g["current_liabilities"] * 100
    elif family == "cagr":
        item = next((v for k, v in log if k == "choice"), "revenue")
        va, vb, periods = fin[item][0], fin[item][-1], n - 1
        if periods >= 3:
            out["root over periods - 1"] = ((vb / va) ** (1 / (periods - 1)) - 1) * 100
        if fin[item][1] > 0:
            out["CAGR from the second year"] = ((vb / fin[item][1]) ** (1 / (periods - 1)) - 1) * 100
        yearly = [pct(fin[item][i + 1], fin[item][i]) for i in range(periods) if fin[item][i] > 0]
        if len(yearly) > 1:
            out["median yearly change"] = statistics.median(yearly)
    elif family == "margin_pp_change":
        item = first(log, "choice")
        a, b = sorted(first(log, "sample"))
        m = [F(fin[item][t]) / F(fin["revenue"][t]) * 100 for t in (a, b)]
        out["margins rounded to 0.1 before subtracting"] = \
            round(float(m[1]), 1) - round(float(m[0]), 1)
        out["change of margin over cost of revenue"] = (
            F(fin[item][b]) / F(fin["cogs"][b]) - F(fin[item][a]) / F(fin["cogs"][a])) * 100
    return {k: float(v) for k, v in out.items() if v is not None}


def main() -> None:
    splits = regenerate()
    on_disk = {}
    for name in splits:
        with open(ROOT / "data/generated" / f"{name}.jsonl", encoding="utf-8") as f:
            on_disk[name] = [json.loads(line)["id"] for line in f]
        if on_disk[name] != [it.id for it in splits[name]]:
            raise SystemExit(f"{name}: regenerated items differ from data/generated")
    rows = []
    for name, items in splits.items():
        by_family = defaultdict(list)
        for it in items:
            by_family[it.family].append(it)
        for family, its in sorted(by_family.items()):
            hits, any_hit, checked = defaultdict(int), 0, defaultdict(int)
            for it in its:
                fam, fin, years, rows_, log = CAPTURED[it.id]
                paid = False
                for method, value in methods(fam, fin, years, rows_, log).items():
                    checked[method] += 1
                    if math.isfinite(value) and relaxed_match(value, it.answer, it.decimals,
                                                              "value"):
                        hits[method] += 1
                        paid = paid or method not in APPROXIMATIONS
                any_hit += paid
            for method in sorted(checked):
                rows.append({"split": name, "family": family, "method": method,
                             "kind": "approximation" if method in APPROXIMATIONS else "wrong",
                             "items_checked": checked[method], "paid": hits[method],
                             "rate": round(hits[method] / checked[method], 4)})
            rows.append({"split": name, "family": family, "method": "ANY wrong method",
                         "kind": "wrong",
                         "items_checked": len(its), "paid": any_hit,
                         "rate": round(any_hit / len(its), 4)})
    out = ROOT / "results/m2/residual_wrong_methods.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["method"] == "ANY wrong method" or r["rate"] >= 0.02:
            print(f"{r['split']:<14} {r['family']:<19} {r['kind']:<13} {r['method']:<48} "
                  f"{r['paid']:>4}/{r['items_checked']:<5} {100 * r['rate']:5.1f}%")


if __name__ == "__main__":
    main()
