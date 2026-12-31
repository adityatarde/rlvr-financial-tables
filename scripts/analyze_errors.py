"""Look inside the two largest failure labels of an evaluation run.

    uv run python scripts/analyze_errors.py results/m2

The scorer's taxonomy says what kind of wrong answer each completion gave. This
script asks the next question for the two labels that dominate the baseline:

near_miss (within the old 1% band, wrong at the requested precision). The
script finds the last unrounded value the completion wrote (more decimals than
requested) that rounds to the model's answer, and asks whether that value was
right:

- imprecise_intermediate: the written value is wrong at the precision it was
  written to (a long division or root off in the third or fourth significant
  digit). It also records whether the correct value written to the same number
  of digits would have rounded to the gold, i.e. whether more digits would
  have been needed at all.
- double_rounding: the written value is right at its own precision (correctly
  rounded or truncated) and rounding it again gave the wrong answer
  (7.2455 -> 7.25 -> 7.3).
- not_shown: no such value is written, so the cause cannot be read from the
  text.

wrong_cell on questions about operating income or operating margin (any of the
phrasings the templates use): how many completions mention income before taxes
or pretax income (used that row as operating income), and how many of the rest
mention interest (subtracted interest expense while rebuilding operating
income). Keyword matches, checked by hand on a sample; see the build log.

other (no label): how many are within 5% of the gold, a rough sign that the
method was right and the arithmetic slipped just outside the 1% band.

Writes <run>/error_analysis.json.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["test_id", "test_template", "test_range", "test_type"]
UNROUNDED = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+")
PRETAX = re.compile(r"income before (?:income )?tax|pre-?tax", re.I)
INTEREST = re.compile(r"interest", re.I)
OPERATING = re.compile(r"operating (?:income|margin|profit)|income from operations", re.I)


def rhu(x: Decimal, d: int) -> Decimal:
    return x.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def trunc(x: Decimal, d: int) -> Decimal:
    return x.quantize(Decimal(1).scaleb(-d), rounding=ROUND_DOWN)


def near_miss_kind(item: dict, rec: dict) -> tuple[str, bool | None]:
    """Return (kind, digits_were_enough). digits_were_enough is set only for
    imprecise_intermediate: True when the correct value, written to the same
    number of decimals, would have rounded to the gold."""
    d = item["decimals"]
    gold = Decimal(str(item["answer"]))
    pred = Decimal(str(rec["pred"]))
    percent = item["unit"] == "percent"
    if percent and abs(pred) < 1 <= abs(gold):
        pred *= 100  # the fraction form of a percent answer
    pred = rhu(pred, d)  # the answer as the reward reads it (3.45 -> 3.5)
    last = None
    for m in UNROUNDED.finditer(rec["completion"]):
        text = m.group().replace(",", "")
        nd = len(text.split(".")[1])
        v = Decimal(text)
        forms = [(v, nd)]
        if percent:
            forms.append((v * 100, nd - 2))  # a fraction written for a percent
        for val, places in forms:
            if places > d and rhu(val, d) == pred:
                last = (val, places)
    if last is None:
        return "not_shown", None
    val, places = last
    if val in (rhu(gold, places), trunc(gold, places)):
        return "double_rounding", None
    return "imprecise_intermediate", rhu(rhu(gold, places), d) == rhu(gold, d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()

    out: dict = {"near_miss": {}, "wrong_cell": {}, "other": {}}
    nm_all, wc_all, ot_all = Counter(), Counter(), Counter()
    for split in SPLITS:
        items = {}
        with open(ROOT / "data" / "generated" / f"{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                items[d["id"]] = d
        path = args.run / "completions" / f"{split}_greedy.jsonl.gz"
        if not path.exists():
            continue
        nm, wc, ot = Counter(), Counter(), Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                item = items[rec["id"]]
                if rec["failure"] == "near_miss":
                    kind, enough = near_miss_kind(item, rec)
                    nm[kind] += 1
                    if enough:
                        nm["imprecise_with_enough_digits"] += 1
                elif rec["failure"] == "other":
                    ot["total"] += 1
                    gold = item["answer"]
                    if rec["pred"] is not None and abs(rec["pred"] - gold) <= 0.05 * abs(gold):
                        ot["within_5pct"] += 1
                elif rec["failure"] == "wrong_cell":
                    wc["total"] += 1
                    if OPERATING.search(item["question"]):
                        wc["operating_questions"] += 1
                        if PRETAX.search(rec["completion"]):
                            wc["used_income_before_taxes"] += 1
                        elif INTEREST.search(rec["completion"]):
                            wc["subtracted_interest"] += 1
        out["near_miss"][split] = dict(nm)
        out["wrong_cell"][split] = dict(wc)
        out["other"][split] = dict(ot)
        nm_all.update(nm)
        wc_all.update(wc)
        ot_all.update(ot)
    out["near_miss"]["all"] = dict(nm_all)
    out["wrong_cell"]["all"] = dict(wc_all)
    out["other"]["all"] = dict(ot_all)

    (args.run / "error_analysis.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
