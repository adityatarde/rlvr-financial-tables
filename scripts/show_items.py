"""Print items from a JSONL file in readable form.

    uv run python scripts/show_items.py data/samples/test_type.jsonl --n 2
"""

import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--family", default=None)
    args = p.parse_args()
    shown = 0
    with open(args.path) as f:
        for line in f:
            d = json.loads(line)
            if args.family and d["family"] != args.family:
                continue
            print("=" * 72)
            print(f"{d['id']}  family={d['family']}  template={d['template_id']}  "
                  f"steps={d['n_steps']}")
            print(d["table"])
            print()
            print("Q:", d["question"])
            print(f"gold: {d['answer']} -> {d['answer_rounded']} ({d['unit']}, "
                  f"{d['decimals']} dp)")
            print("distractors:", {k: v[:4] for k, v in d["distractors"].items()})
            shown += 1
            if shown >= args.n:
                break


if __name__ == "__main__":
    main()
