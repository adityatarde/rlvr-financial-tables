"""Milestone M1, part 2: what does sampling a GRPO group cost on this GPU?

    uv run python scripts/m1_group_sweep.py

GRPO samples G completions per prompt before every update, so the time and
memory to generate a group sets the cost of RL. This script generates groups of
size G = 1, 2, 4, 8, 16, 32 for the running example (temperature 1.0, as GRPO
samples), three repeats each, and records:

  seconds      wall time to generate the whole group
  gen_tokens   completion tokens actually produced (up to each end-of-turn)
  tok_per_s    gen_tokens / seconds, the throughput
  peak_gib     peak GPU memory during the call
  n_correct    how many of the G answers were 15.7

Output: results/m1/group_sweep.csv and results/m1/completion_lengths.csv
"""

import csv
import re
import time
from pathlib import Path

import torch

from rlvr_fin.modeling import load_model, load_tokenizer
from rlvr_fin.prompts import build_messages

TABLE = """Income statement (USD thousands)
                    FY2024    FY2025
Revenue             48,200    53,900
Cost of revenue     29,100    31,800
Operating expenses  11,400    12,700"""
QUESTION = (
    "By what percent did gross profit grow from FY2024 to FY2025? "
    "Answer as a percentage rounded to one decimal place."
)
GOLD = 15.7
GROUP_SIZES = [1, 2, 4, 8, 16, 32]
REPEATS = 3
MAX_NEW_TOKENS = 512  # TRL's GRPO default for max_completion_length
OUT = Path("results/m1")

ANSWER_RE = re.compile(r"^\s*Answer:\s*(-?[\d.]+)\s*%?\s*$", re.MULTILINE)


def is_correct(text: str) -> bool:
    matches = ANSWER_RE.findall(text)
    return len(matches) == 1 and abs(float(matches[0]) - GOLD) < 1e-9


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer()
    model = load_model()
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id

    prompt = tokenizer.apply_chat_template(
        build_messages(TABLE, QUESTION), tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    n_prompt = inputs["input_ids"].shape[1]

    # Warm-up: the first call pays one-off CUDA setup costs that are not part of
    # steady-state sampling.
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=16, do_sample=False)

    rows, lengths = [], []
    for g in GROUP_SIZES:
        for rep in range(REPEATS):
            torch.manual_seed(1000 * g + rep)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    num_return_sequences=g,
                )
            torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30

            completions = out[:, n_prompt:]
            gen_tokens, n_correct = 0, 0
            for seq in completions:
                ids = seq.tolist()
                # Length up to and including the end-of-turn token; the rest is
                # padding added because other sequences in the batch ran longer.
                n = ids.index(eos) + 1 if eos in ids else len([i for i in ids if i != pad])
                gen_tokens += n
                lengths.append({"group_size": g, "repeat": rep, "tokens": n,
                                "hit_limit": eos not in ids})
                n_correct += is_correct(tokenizer.decode(seq, skip_special_tokens=True))

            row = {
                "group_size": g, "repeat": rep, "seconds": round(secs, 3),
                "gen_tokens": gen_tokens, "tok_per_s": round(gen_tokens / secs, 1),
                "peak_gib": round(peak, 3), "n_correct": n_correct,
                "max_len_in_group": int(completions.shape[1]),
            }
            rows.append(row)
            print(row, flush=True)

    with open(OUT / "group_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "completion_lengths.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lengths[0]))
        w.writeheader()
        w.writerows(lengths)
    print(f"prompt tokens: {n_prompt}")


if __name__ == "__main__":
    main()
