"""Summarize an evaluation run into tables and figures.

    uv run python scripts/report.py results/m2 --label "Qwen3-4B-Instruct-2507, zero-shot"

Reads <run>/completions/*.jsonl.gz and writes:
  <run>/summary.md            the tables, in Markdown
  <run>/summary.json          the same numbers, machine-readable
  <run>/figures/*.png|svg     figures

Columns. "Correct" is the GRPO reward: the right value at the requested
precision, in any reasonable form. "Strict" also demands the requested form.
"Old band" is a sensitivity row only: the discarded reward, which accepted any
answer within max(1% of the gold, half a unit of the requested precision). It
is a superset of Correct, so Old band minus Correct counts the near-misses the
old reward would have paid for.
"""

import collections
import gzip
import json
import argparse
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

from rlvr_fin.plotting import SERIES, TEXT_2, save, setup
from rlvr_fin.stats import pass_at_k, wilson

SPLIT_ORDER = ["test_id", "test_template", "test_range", "test_type", "finqa"]
SPLIT_LABEL = {"test_id": "In-distribution", "test_template": "Held-out phrasing",
               "test_range": "Held-out number range", "test_type": "Held-out question types",
               "finqa": "FinQA (real filings)", "val": "Validation"}
FAILURES = ["truncated", "format", "sign", "rounding", "wrong_cell", "wrong_operation",
            "scale", "decimal_dropped", "ambiguous", "near_miss", "other"]
# The figure has eight colours: cut-off answers join format failures (neither
# has a usable answer), and the two rarest categories fold into "other".
FIG_FAILURES = ["format", "sign", "rounding", "wrong_cell", "wrong_operation", "scale",
                "near_miss", "other"]
FIG_FOLD = {"truncated": "format", "decimal_dropped": "other", "ambiguous": "other"}
FIG_NAMES = {"format": "format or cut off", "near_miss": "near miss (right method?)"}


def load(run: Path) -> dict[tuple[str, str], list[dict]]:
    out = {}
    for path in sorted((run / "completions").glob("*.jsonl.gz")):
        split, mode = path.name.replace(".jsonl.gz", "").rsplit("_", 1)
        with gzip.open(path, "rt") as f:
            recs = [json.loads(line) for line in f]
        if not recs:
            raise SystemExit(f"{path} is empty")
        if mode == "greedy" and split not in SPLIT_ORDER:
            raise SystemExit(f"{path}: greedy split {split!r} is not in the report")
        out[(split, mode)] = recs
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def ci(t) -> str:
    return f"{pct(t[0])} [{pct(t[1])}, {pct(t[2])}]"


def greedy_tables(data):
    rows, fam_rows, fail_rows = [], [], []
    for split in SPLIT_ORDER:
        recs = data.get((split, "greedy"))
        if not recs:
            continue
        n = len(recs)
        has_strict = recs[0]["strict"] is not None
        rows.append({
            "split": split, "n": n,
            "relaxed": wilson(sum(x["relaxed"] for x in recs), n),
            "strict": wilson(sum(bool(x["strict"]) for x in recs), n) if has_strict else None,
            "old_band": sum(x["old_band"] for x in recs) / n,
            "truncated": sum(x["truncated"] for x in recs) / n,
            "format_fail": sum(x["parse_status"] != "ok" and not x["truncated"]
                               for x in recs) / n,
            "median_tokens": statistics.median(x["n_tokens"] for x in recs),
        })
        by_fam = collections.defaultdict(list)
        for x in recs:
            by_fam[x["family"]].append(x)
        for fam, xs in sorted(by_fam.items()):
            fam_rows.append({
                "split": split, "family": fam, "n": len(xs),
                "relaxed": wilson(sum(x["relaxed"] for x in xs), len(xs)),
                "strict": (wilson(sum(bool(x["strict"]) for x in xs), len(xs))
                           if has_strict else None),
                "truncated": sum(x["truncated"] for x in xs) / len(xs)})
        wrong = [x for x in recs if not x["relaxed"]]
        counts = collections.Counter(x["failure"] for x in wrong)
        fail_rows.append({"split": split, "n_wrong": len(wrong),
                          **{f: counts.get(f, 0) for f in FAILURES}})
    return rows, fam_rows, fail_rows


def sampled_tables(data):
    out = {}
    for (split, mode), recs in data.items():
        if mode != "sampled":
            continue
        by_item = collections.defaultdict(list)
        for x in recs:
            by_item[x["id"]].append(x)
        n_per = {i: len(v) for i, v in by_item.items()}
        k = min(n_per.values())
        # One run always gives every item k samples. Uneven counts mean merged or
        # resumed files, and the histogram and pass@k would mix different k.
        if k != max(n_per.values()):
            raise SystemExit(f"{split}: items have {k} to {max(n_per.values())} samples; "
                             f"regenerate the file instead of merging runs")
        if len({(x["id"], x["sample"]) for x in recs}) != len(recs):
            raise SystemExit(f"{split}: duplicate (id, sample) records")
        counts = {i: sum(x["relaxed"] for x in v) for i, v in by_item.items()}
        fam = {i: v[0]["family"] for i, v in by_item.items()}
        hist = collections.Counter(counts.values())
        n_items = len(counts)
        ks = sorted({kk for kk in (1, 2, 4, 8, k) if kk <= k})

        def summarize(ids):
            cs = [counts[i] for i in ids]
            return {
                "n": len(ids),
                "pass_at": {kk: statistics.mean(pass_at_k(n_per[i], counts[i], kk)
                                                for i in ids) for kk in ks},
                "all_wrong": sum(c == 0 for c in cs) / len(cs),
                "all_right": sum(counts[i] == n_per[i] for i in ids) / len(cs),
                "mixed": sum(0 < counts[i] < n_per[i] for i in ids) / len(cs),
            }
        out[split] = {"k": k, "items": n_items, "ks": ks,
                      "hist": {c: hist.get(c, 0) for c in range(k + 1)},
                      **summarize(list(counts)),
                      "per_family": {f: summarize([i for i in counts if fam[i] == f])
                                     for f in sorted(set(fam.values()))}}
    return out


def write_markdown(run, label, rows, fam_rows, fail_rows, samp):
    L = [f"# Evaluation: {label}", "",
         "Accuracy in percent with a 95% Wilson interval. Greedy decoding, one answer per "
         "item. Correct = right value at the requested precision (the GRPO reward); "
         "Strict = also in the requested form; Old band = the discarded 1%-or-half-unit "
         "reward, sensitivity only. FinQA states no precision, so its Correct is a 1% "
         "relative match (or the benchmark's own display answer) and Strict does not apply.",
         "",
         "| Split | n | Correct | Strict | Old band | Truncated | Format failures | "
         "Median tokens |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        strict = ci(r["strict"]) if r["strict"] else "n/a"
        within = "n/a" if r["split"] == "finqa" else pct(r["old_band"])
        L.append(f"| {SPLIT_LABEL[r['split']]} | {r['n']} | {ci(r['relaxed'])} | {strict} | "
                 f"{within} | {pct(r['truncated'])} | {pct(r['format_fail'])} | "
                 f"{r['median_tokens']:.0f} |")
    L += ["", "## Accuracy by question family", "",
          "| Split | Family | n | Correct | Strict | Truncated |", "|---|---|---|---|---|---|"]
    for r in fam_rows:
        if r["split"] == "finqa":
            continue
        L.append(f"| {SPLIT_LABEL[r['split']]} | {r['family']} | {r['n']} | "
                 f"{ci(r['relaxed'])} | {pct(r['strict'][0])} | {pct(r['truncated'])} |")
    L += ["", "## What the wrong answers were", "",
          "FinQA items have no precomputed wrong answers, so most FinQA failures can only be "
          "labelled other.", "",
          "| Split | Wrong | " + " | ".join(FAILURES) + " |",
          "|---|---|" + "---|" * len(FAILURES)]
    for r in fail_rows:
        L.append(f"| {SPLIT_LABEL[r['split']]} | {r['n_wrong']} | " +
                 " | ".join(str(r[f]) for f in FAILURES) + " |")
    for split, s in samp.items():
        ks = s["ks"]
        L += ["", f"## Sampled answers on {SPLIT_LABEL.get(split, split)} "
              f"({s['items']} items x {s['k']} samples, temperature 1.0)", "",
              ", ".join(f"pass@{kk} {pct(s['pass_at'][kk])}" for kk in ks) + ". "
              f"Items all wrong: {pct(s['all_wrong'])}%, all right: {pct(s['all_right'])}%, "
              f"mixed (GRPO can learn from these): {pct(s['mixed'])}%.", "",
              "| Family | n | " + " | ".join(f"pass@{kk}" for kk in ks) +
              " | all wrong | all right | mixed |",
              "|---|---|" + "---|" * (len(ks) + 3)]
        for f, v in s["per_family"].items():
            L.append(f"| {f} | {v['n']} | " +
                     " | ".join(pct(v["pass_at"][kk]) for kk in ks) +
                     f" | {pct(v['all_wrong'])} | {pct(v['all_right'])} | {pct(v['mixed'])} |")
    (run / "summary.md").write_text("\n".join(L) + "\n")


def _errorbar(ax, x, y, t, **kw):
    p, lo, hi = t
    ax.errorbar(100 * p, y, xerr=[[100 * (p - lo)], [100 * (hi - p)]], **kw)


def figures(run, label, rows, fam_rows, fail_rows, samp):
    setup()
    fig_dir = run / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("no greedy splits: figures skipped")
        return

    # 1. Accuracy by split, correct and strict, with intervals (dot plot).
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ys = list(range(len(rows)))[::-1]
    for offset, key, color, series in [(0.12, "relaxed", SERIES[0], "Correct (training reward)"),
                                       (-0.12, "strict", SERIES[1], "Strict form (reported only)")]:
        first = True
        for y, r in zip(ys, rows):
            if r[key] is None:
                continue
            _errorbar(ax, None, y + offset, r[key], fmt="o", color=color, capsize=3,
                      elinewidth=1, label=series if first else None)
            first = False
    ax.set_yticks(ys, [SPLIT_LABEL[r["split"]] for r in rows])
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%), 95% Wilson interval")
    ax.set_title(f"Accuracy by test split: {label}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9,
              frameon=False)
    fig.tight_layout()
    save(fig, fig_dir / "fig1_accuracy_by_split")

    # 2. Accuracy by family on the in-distribution split.
    fams = sorted((r for r in fam_rows if r["split"] == "test_id"),
                  key=lambda r: r["relaxed"][0])
    if fams:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for i, r in enumerate(fams):
            p, lo, hi = r["relaxed"]
            ax.barh(i, 100 * p, color=SERIES[0], height=0.6)
            _errorbar(ax, None, i, r["relaxed"], color=TEXT_2, capsize=2, elinewidth=1)
            ax.text(min(100 * hi + 1.5, 101), i, f"{100 * p:.0f}%", va="center", fontsize=9,
                    color=TEXT_2)
        ax.set_yticks(range(len(fams)), [r["family"] for r in fams])
        ax.set_xlim(0, 110)
        ax.set_xlabel("Accuracy (%), in-distribution test split")
        ax.set_title(f"Accuracy by question family: {label}")
        fig.tight_layout()
        save(fig, fig_dir / "fig2_accuracy_by_family")

    # 3. Per-item success counts under sampling.
    for split, s in samp.items():
        k = s["k"]
        cs = list(range(k + 1))
        vals = [s["hist"][c] for c in cs]
        colors = [SERIES[1] if c in (0, k) else SERIES[0] for c in cs]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(cs, vals, color=colors, width=0.8, edgecolor="white", linewidth=2)
        ax.set_xticks(cs)
        ax.set_xlabel(f"Correct answers out of {k} samples (same prompt)")
        ax.set_ylabel("Items")
        ax.set_title(f"Per-item success when sampled: {label}")
        ax.text(0.02, 0.95, f"orange: all wrong or all right, no GRPO signal "
                f"({pct(s['all_wrong'] + s['all_right'])}% of items)\n"
                f"blue: mixed, GRPO can learn ({pct(s['mixed'])}%)",
                transform=ax.transAxes, va="top", fontsize=9, color=TEXT_2)
        fig.tight_layout()
        save(fig, fig_dir / f"fig3_per_item_success_{split}")

    # 4. Failure taxonomy as shares of wrong answers per split.
    shown = [r for r in fail_rows if r["n_wrong"] > 0 and r["split"] != "finqa"]
    if shown:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ys = list(range(len(shown)))[::-1]
        colors = dict(zip(FIG_FAILURES, SERIES[:7] + ["#999999"]))
        present = set()
        for y, r in zip(ys, shown):
            folded = {f: r[f] for f in FIG_FAILURES}
            for src, dst in FIG_FOLD.items():
                folded[dst] += r[src]
            left = 0.0
            for f in FIG_FAILURES:
                share = 100 * folded[f] / r["n_wrong"]
                if share > 0:
                    present.add(f)
                    ax.barh(y, share, left=left, color=colors[f], height=0.6,
                            edgecolor="white", linewidth=2)
                    if share >= 7:
                        ax.text(left + share / 2, y, f"{share:.0f}", ha="center",
                                va="center", fontsize=8, color="white")
                left += share
        ax.set_yticks(ys, [f"{SPLIT_LABEL[r['split']]} (n={r['n_wrong']})" for r in shown])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of wrong answers (%)")
        ax.set_title(f"What kind of mistake: {label}")
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in FIG_FAILURES
                   if f in present]
        ax.legend(handles, [FIG_NAMES.get(f, f.replace("_", " ")) for f in FIG_FAILURES
                            if f in present],
                  loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=9)
        fig.tight_layout()
        save(fig, fig_dir / "fig4_failure_taxonomy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--label", required=True, help='model and setting, e.g. "base, zero-shot"')
    args = p.parse_args()
    run = Path(args.run)
    data = load(run)
    rows, fam_rows, fail_rows = greedy_tables(data)
    samp = sampled_tables(data)
    write_markdown(run, args.label, rows, fam_rows, fail_rows, samp)
    (run / "summary.json").write_text(json.dumps(
        {"label": args.label, "greedy": rows, "by_family": fam_rows, "failures": fail_rows,
         "sampled": samp}, indent=2, default=str))
    figures(run, args.label, rows, fam_rows, fail_rows, samp)
    print((run / "summary.md").read_text())


if __name__ == "__main__":
    main()
