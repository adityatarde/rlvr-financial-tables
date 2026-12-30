"""Figures for milestone M1, from results/m1/*.csv.

    uv run python scripts/plot_m1.py

fig1_group_cost      time, throughput and memory against group size (measured)
fig2_informative     share of GRPO groups that carry a learning signal, as a
                     function of the per-prompt success rate p (computed, not measured)
fig3_lengths         completion lengths over all sampled answers (measured)
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from rlvr_fin.plotting import SERIES, TEXT_2, save, setup

M1 = Path("results/m1")
FIG = M1 / "figures"


def load(name):
    with open(M1 / name) as f:
        return list(csv.DictReader(f))


def fig_group_cost(rows):
    by_g = defaultdict(list)
    for r in rows:
        by_g[int(r["group_size"])].append(r)
    gs = sorted(by_g)
    panels = [("seconds", "Seconds per group"), ("tok_per_s", "Tokens per second"),
              ("peak_gib", "Peak GPU memory (GiB)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (key, title) in zip(axes, panels):
        vals = [[float(r[key]) for r in by_g[g]] for g in gs]
        mean = [statistics.mean(v) for v in vals]
        lo = [m - min(v) for m, v in zip(mean, vals)]
        hi = [max(v) - m for m, v in zip(mean, vals)]
        ax.errorbar(gs, mean, yerr=[lo, hi], color=SERIES[0], marker="o", capsize=3,
                    elinewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(gs, [str(g) for g in gs])
        ax.set_xlabel("Completions per group (G)")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    fig.suptitle("Sampling a group of G answers on one RTX 4090 Laptop GPU "
                 "(Qwen3-4B-Instruct, bf16, mean and range of 3 runs)",
                 x=0.01, ha="left", fontsize=11, color=TEXT_2)
    fig.tight_layout()
    save(fig, FIG / "fig1_group_cost")


def fig_informative():
    ps = [i / 200 for i in range(201)]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for color, g in zip(SERIES, [4, 8, 16]):
        ys = [1 - p**g - (1 - p) ** g for p in ps]
        ax.plot(ps, ys, color=color, label=f"G = {g} completions per group")
    ax.plot([1.0], [0.0], marker="o", color=TEXT_2, markersize=8, clip_on=False)
    ax.annotate("running example:\n8 of 8 correct (p = 1)", xy=(1.0, 0.0), xytext=(-95, 75),
                textcoords="offset points", ha="right", color=TEXT_2, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8))
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 0.04), fontsize=9)
    ax.set_xlabel("Per-prompt success rate p\n"
                  "Computed, not measured: P = 1 - p^G - (1 - p)^G")
    ax.set_ylabel("P(group has a learning signal)")
    ax.set_title("A group teaches GRPO something only if it mixes right and wrong")
    ax.set_ylim(0, 1.08)
    fig.tight_layout()
    save(fig, FIG / "fig2_informative")


def fig_lengths(rows):
    lengths = [int(r["tokens"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(lengths, bins=range(150, 360, 10), color=SERIES[0], edgecolor="white",
            linewidth=2)
    med = statistics.median(lengths)
    ax.axvline(med, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(0.98, 0.92, f"median {med:.0f} tokens\n(dashed line)", transform=ax.transAxes,
            ha="right", va="top", color=TEXT_2, fontsize=10)
    ax.set_xlabel("Completion length (tokens)")
    ax.set_ylabel("Sampled answers")
    ax.set_title(f"Length of {len(lengths)} sampled answers to one question")
    fig.tight_layout()
    save(fig, FIG / "fig3_lengths")


def main():
    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    sweep = load("group_sweep.csv")
    lengths = load("completion_lengths.csv")
    fig_group_cost(sweep)
    fig_informative()
    fig_lengths(lengths)
    by_g = defaultdict(list)
    for r in sweep:
        by_g[int(r["group_size"])].append(r)
    print("G  seconds(mean)  tok/s(mean)  peak GiB  correct")
    for g in sorted(by_g):
        rs = by_g[g]
        print(f"{g:<3}{statistics.mean(float(r['seconds']) for r in rs):>10.1f}"
              f"{statistics.mean(float(r['tok_per_s']) for r in rs):>12.0f}"
              f"{statistics.mean(float(r['peak_gib']) for r in rs):>10.2f}"
              f"{sum(int(r['n_correct']) for r in rs):>6}/{3 * g}")
    ls = [int(r["tokens"]) for r in lengths]
    print(f"lengths: n={len(ls)} median={statistics.median(ls)} min={min(ls)} max={max(ls)} "
          f"hit_limit={sum(r['hit_limit'] == 'True' for r in lengths)}")


if __name__ == "__main__":
    main()
