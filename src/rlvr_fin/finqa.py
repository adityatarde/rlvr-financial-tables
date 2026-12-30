"""The outside check: a slice of the FinQA test set (Chen et al., 2021).

FinQA asks numeric questions about real S&P 500 annual reports: a table plus
surrounding text. Code and data are MIT-licensed (github.com/czyssrs/FinQA,
Copyright 2021 Zhiyu Chen). We download the public test set from a pinned
commit, verify its checksum, keep questions with a numeric answer, and take a
fixed random slice. No FinQA text is stored in this repository: only item ids
(data/finqa_audit.json, data/finqa_slice_ids.json, results/*/finqa_slice.json).
Model completions on FinQA restate its text, so results/*/completions/finqa_*
is git-ignored and only the scores and summaries are committed.

Rendering. The table is rendered from FinQA's original table (table_ori), not
its preprocessed one, which turned dashes into "2014"/"2013" (the Unicode code
points of the em and en dash, with the backslash lost) and merged two-row
headers so that both year groups carried the first year. A header row with
fewer cells than the table is spread across the columns when the spans are
provably equal (the row below repeats with that period); otherwise its labels
are printed as a "(column groups: ...)" caption rather than over the wrong
columns. In the
running text, the same lost escapes are mapped back where that is unambiguous:
"201c"/"201d" are quotes, " 2019s" is an apostrophe-s, and a "2014"/"2013"
glued to the next word is a dash. A free-standing "2013" or "2014" that stood
for a dash cannot be told apart from a year, so it is left as is.

Gold answers. Each item has a display answer (for example "15.7%") and the
executed result of its gold program (exe_ans, for example 0.157). We score
against exe_ans, in percent units when the item is a percentage. An item is
kept only if its two labels agree, allowing for the display's rounding. That
removes self-inconsistent labels, not wrong ones: a wrong gold program with a
matching display passes. So the slice is also hand-audited against the question
and the source text, and items with a wrong or ambiguous gold are listed with a
reason in data/finqa_audit.json and replaced by the next item in the draw.

Excluded on sight, and counted: non-numeric answers, displays that do not parse,
labels that disagree, and questions about a decline, decrease or reduction,
because FinQA writes those golds sometimes as a negative number and sometimes as
a positive magnitude, so no sign convention can be scored consistently.

Scoring. FinQA questions state no precision, so the match is relative: within
1% of exe_ans (percent questions also accept the fraction form), or exactly the
benchmark's own display answer. Strict scoring does not apply.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
import urllib.request
from pathlib import Path

from rlvr_fin.scoring import parse_number

FINQA_COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
URL = f"https://raw.githubusercontent.com/czyssrs/FinQA/{FINQA_COMMIT}/dataset/test.json"
SHA256 = "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/finqa/test.json"
AUDIT = ROOT / "data/finqa_audit.json"
SLICE_IDS = ROOT / "data/finqa_slice_ids.json"

_DECREASE = re.compile(r"\b(declin|decreas|reduc|drop|fall|fell)", re.IGNORECASE)
_UNIT_WORDS = re.compile(r"\s*(million|billion|thousand|per share|grants|shares)\b\.?",
                         re.IGNORECASE)


def download() -> list[dict]:
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, RAW)
    data = RAW.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{RAW} has sha256 {digest}, expected {SHA256}")
    return json.loads(data)


def _clean_cell(cell: str) -> str:
    cell = re.sub(r"<sup>.*?</sup>", "", cell, flags=re.IGNORECASE | re.DOTALL)  # footnotes
    cell = re.sub(r"<[^>]+>", "", cell)
    return " ".join(html.unescape(cell).split())


def _clean_text(text: str) -> str:
    text = re.sub(r"(\S) 2019(s)\b", r"\1'\2", text)       # "inc . 2019s" too
    # Doubled single quotes: "2018 2018roars 2019 2019" -> "roars".
    text = re.sub(r"\b2018 2018(?=[a-z])", '"', text)
    text = re.sub(r"(?<=[a-z]) 2019 2019(?=\W|$)", ' "', text)
    # A dash glued to a word ("2014during", "governance 2014director") cannot be
    # a year. A free-standing "2014" can, so it is left alone.
    text = re.sub(r"\b2014(?=[a-z])", "\u2014", text)
    text = re.sub(r"\b2013(?=[a-z])", "\u2013", text)
    text = re.sub(r"(\\n)+\s*$", "", text)                 # literal "\n" at the end
    # Left quote, standalone or glued to the next word ("201cfifo", "201cs&p").
    text = re.sub(r"\b201c(?=\w|\s|$)", '"', text)
    # Right quote, standalone or before an "s" ("201ds").
    text = re.sub(r"\b201d(?=s\b|\W|$)", '"', text)
    return text


def _spread_header(row: list[str], width: int, below: list[str] | None) -> list[str] | None:
    """['', '2010', '2009'] over 5 columns -> ['', '2010', '2010', '2009', '2009'].

    Spread only when the evidence says the groups have equal spans: every group
    label is non-empty, the spans divide the columns evenly, and the row below
    repeats with that period (['', 'Amount', '%', 'Amount', '%']). Otherwise
    return None: the caller prints the labels as a caption, because putting
    them over the wrong columns is worse than not aligning them at all."""
    groups = len(row) - 1
    if not (0 < groups < width - 1 and (width - 1) % groups == 0):
        return None
    if not all(c.strip() for c in row[1:]):
        return None
    span = (width - 1) // groups
    sub = (below or [])[1:]
    if len(sub) != width - 1 or any(sub[k] != sub[k + span] for k in range(len(sub) - span)):
        return None
    return [row[0]] + [c for c in row[1:] for _ in range(span)]


def render(entry: dict) -> str:
    rows = [[_clean_cell(c) for c in r] for r in entry["table_ori"]]
    width = max(len(r) for r in rows)
    lines = []
    for i, r in enumerate(rows):
        if len(r) < width:
            spread = _spread_header(r, width, rows[i + 1] if i + 1 < len(rows) else None)
            if spread is None:
                labels = "; ".join(c for c in r if c.strip())
                lines.append(f"(column groups: {labels})" if labels else "")
                continue
            r = spread
        lines.append(" | ".join(r))
    table = "\n".join(x for x in lines if x)
    pre = _clean_text(" ".join(entry.get("pre_text", [])))
    post = _clean_text(" ".join(entry.get("post_text", [])))
    return f"{pre}\n\nTable:\n{table}\n\n{post}".strip()


def _decimals(s: str) -> int:
    s = s.strip().rstrip("%")
    return len(s.split(".")[1]) if "." in s else 0


def _parse_display(display: str) -> float | None:
    s = _UNIT_WORDS.sub("", display.replace("%", "")).strip().rstrip(".").strip()
    if re.fullmatch(r"[\d.]+\s*:\s*1", s):  # a ratio written "1.371:1"
        s = s.split(":")[0]
    return parse_number(s)


def _audit() -> dict[str, str]:
    if not AUDIT.exists():
        return {}
    return {x["id"]: x["category"] for x in json.loads(AUDIT.read_text())["excluded"]}


def candidates(seed: int = 0) -> tuple[list[dict], dict]:
    """Every usable item, in the fixed random order the slice is drawn from, and
    counts of the items excluded before the audit, by reason."""
    data = download()
    stats = {"total": len(data), "non_numeric": 0, "display_unparseable": 0,
             "decrease_wording": 0, "labels_disagree": 0}
    items = []
    for e in data:
        qa = e["qa"]
        exe, display = qa.get("exe_ans"), str(qa.get("answer", "")).strip()
        if not isinstance(exe, (int, float)) or isinstance(exe, bool):
            stats["non_numeric"] += 1
            continue
        shown = _parse_display(display)
        if shown is None:
            stats["display_unparseable"] += 1
            continue
        if _DECREASE.search(qa["question"]):
            stats["decrease_wording"] += 1
            continue
        # The display answer is rounded ("14%" for 0.14464), so agreement allows
        # half a unit of its last shown digit, plus 1%.
        tol_abs = 0.5 * 10.0 ** -_decimals(display)

        def agrees(g: float, s: float = shown) -> bool:
            return abs(s - g) <= tol_abs + 0.01 * abs(g)

        # Percent answers usually execute to a fraction (0.157 for 15.7%). Some
        # programs already return percent units, and some percent displays
        # omit the % sign. All of these are consistent labels.
        options = [("percent", float(exe) * 100), ("value", float(exe))]
        if display.endswith("%"):
            options = [("percent", float(exe) * 100), ("percent", float(exe))]
        match = next(((u, g) for u, g in options if agrees(g)), None)
        if match is None:
            stats["labels_disagree"] += 1
            continue
        unit, gold = match
        items.append({
            "id": f"finqa-{e['id']}", "split": "finqa", "family": "finqa",
            "table": render(e), "question": _clean_text(qa["question"]),
            "answer": gold, "answer_rounded": shown, "decimals": None, "unit": unit,
            "distractors": {}, "program": qa.get("program", ""),
        })
    stats["usable"] = len(items)
    random.Random(seed).shuffle(items)
    return items, stats


def draw_slice(n: int = 200, seed: int = 0) -> list[str]:
    """The first n candidates that the hand audit did not exclude. Every one
    must have been audited."""
    items, _ = candidates(seed)
    audit = _audit()
    audited = set(json.loads(AUDIT.read_text())["audited_ids"]) if AUDIT.exists() else set()
    ids = [it["id"] for it in items if it["id"] not in audit][:n]
    unaudited = [i for i in ids if i not in audited]
    if unaudited:
        raise RuntimeError(f"{len(unaudited)} slice items were never audited, e.g. {unaudited[0]}")
    return ids


def load_slice(n: int = 200, seed: int = 0) -> tuple[list[dict], dict]:
    """The frozen slice. Its ids are stored in data/finqa_slice_ids.json the
    first time it is drawn, and every later run loads exactly those items, so a
    change to the filters can never silently swap items in or out (the draw
    order depends on how many items pass the filters). If a frozen id stops
    being usable, this fails loudly instead of substituting another item."""
    items, stats = candidates(seed)
    if not SLICE_IDS.exists():
        frozen = {"seed": seed, "n": n, "ids": draw_slice(n, seed)}
        SLICE_IDS.write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8", newline="\n")
    frozen = json.loads(SLICE_IDS.read_text())
    if frozen["n"] != n or frozen["seed"] != seed:
        raise RuntimeError(f"{SLICE_IDS} holds n={frozen['n']}, seed={frozen['seed']}")
    by_id = {it["id"]: it for it in items}
    audit = _audit()
    audited = set(json.loads(AUDIT.read_text())["audited_ids"])
    bad = [i for i in frozen["ids"] if i not in by_id or i in audit or i not in audited]
    if len(set(frozen["ids"])) != len(frozen["ids"]):
        raise RuntimeError(f"{SLICE_IDS} has duplicate ids")
    if bad:
        raise RuntimeError(f"{len(bad)} frozen slice ids are no longer usable, e.g. {bad[0]}")
    sliced = [by_id[i] for i in frozen["ids"]]
    stats.update({"audited": len(json.loads(AUDIT.read_text())["audited_ids"]),
                  "audit_excluded": len(audit), "slice": len(sliced), "seed": seed,
                  "ids": frozen["ids"]})
    return sliced, stats
