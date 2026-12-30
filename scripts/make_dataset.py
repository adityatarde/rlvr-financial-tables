"""Generate every split and write it to disk.

    uv run python scripts/make_dataset.py

data/generated/<split>.jsonl   all items (regenerable from the seeds, not committed)
data/samples/<split>.jsonl     two items per question family, committed for reading
results/m2/dataset_stats.csv   counts per split and family
"""

import collections
import csv
import json
from pathlib import Path

from rlvr_fin.generator import generate_all

OUT = Path("data/generated")
SAMPLES = Path("data/samples")
STATS = Path("results/m2")


def main() -> None:
    for p in (OUT, SAMPLES, STATS):
        p.mkdir(parents=True, exist_ok=True)
    splits = generate_all()
    rows = []
    for name, items in splits.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for it in items:
                f.write(json.dumps(it.to_dict()) + "\n")
        per_family = collections.defaultdict(list)
        for it in items:
            per_family[it.family].append(it)
        with open(SAMPLES / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for fam in sorted(per_family):
                for it in per_family[fam][:2]:
                    f.write(json.dumps(it.to_dict()) + "\n")
        for fam, its in sorted(per_family.items()):
            rows.append({"split": name, "family": fam, "n": len(its),
                         "mean_steps": round(sum(i.n_steps for i in its) / len(its), 2)})
        print(f"{name:<14} {len(items):>5} items  " +
              "  ".join(f"{f}={len(v)}" for f, v in sorted(per_family.items())))
    with open(STATS / "dataset_stats.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
