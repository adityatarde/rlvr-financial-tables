"""Milestone M1: run the base model zero-shot on one item and look at everything.

    uv run python scripts/zero_shot_demo.py

It prints four things, each of which can silently break later work:
  1. the exact text the chat template produces (what the model really sees),
  2. how the numbers in it are split into tokens,
  3. the greedy answer, which is how evaluation will decode,
  4. eight sampled answers at temperature 1.0, which is how GRPO will sample.
     How many of the eight are right is the per-prompt success rate that decides
     whether GRPO gets any learning signal from this item.
"""

import argparse
import time

import torch

from rlvr_fin.modeling import BASE_MODEL_ID, load_model, load_tokenizer
from rlvr_fin.prompts import build_messages

# The running example from the design notes. Correct answer: 15.7
TABLE = """Income statement (USD thousands)
                    FY2024    FY2025
Revenue             48,200    53,900
Cost of revenue     29,100    31,800
Operating expenses  11,400    12,700"""
QUESTION = (
    "By what percent did gross profit grow from FY2024 to FY2025? "
    "Answer as a percentage rounded to one decimal place."
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL_ID)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model)

    # 1. What the model actually sees.
    messages = build_messages(TABLE, QUESTION)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print("=" * 30, "1. rendered prompt")
    print(prompt)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    n_prompt = inputs["input_ids"].shape[1]
    print(f"[{n_prompt} prompt tokens]")

    # 2. How numbers are tokenized.
    print("=" * 30, "2. tokenization of '48,200 - 29,100 = 19,100'")
    ids = tokenizer("48,200 - 29,100 = 19,100", add_special_tokens=False)["input_ids"]
    print([tokenizer.decode([i]) for i in ids])

    # 3. Greedy decoding: deterministic, used for evaluation.
    print("=" * 30, "3. greedy answer")
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    completion = out[0, n_prompt:]
    print(tokenizer.decode(completion, skip_special_tokens=True))
    secs = time.perf_counter() - t0
    print(f"[{len(completion)} tokens in {secs:.1f}s, {len(completion) / secs:.0f} tok/s]")
    print(f"[ends with end-of-turn token: {completion[-1].item() == tokenizer.eos_token_id}]")

    # 4. Sampling, as GRPO will do it: a group of completions for one prompt.
    print("=" * 30, f"4. {args.samples} sampled answers at temperature 1.0")
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            num_return_sequences=args.samples,
        )
    secs = time.perf_counter() - t0
    for i, seq in enumerate(out):
        text = tokenizer.decode(seq[n_prompt:], skip_special_tokens=True)
        last = text.strip().splitlines()[-1] if text.strip() else "<empty>"
        print(f"  sample {i}: {last}")
    print(f"[group of {args.samples} in {secs:.1f}s]")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
