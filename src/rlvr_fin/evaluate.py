"""Batched generation and scoring for any list of items.

Two decoding modes, for two different questions:

- greedy (temperature 0, one answer per item): "what does the model answer?"
  This is the accuracy we report. It has no sampling noise, so the only noise
  left is which items happen to be in the test set.
- sampled (temperature 1.0, k answers per item, the way GRPO samples): "how
  often does the model get this item right?" The per-item success rate decides
  whether GRPO can learn from the item: 0 of k or k of k gives no signal.

Batching. Prompts are sorted by length and generated in batches, padded on the
LEFT. A decoder-only model generates by appending tokens on the right, so each
prompt's last real token must sit at the right edge of the batch. With right
padding, shorter prompts would be followed by pad tokens and the model would
continue from padding.

GPU memory. Most of a batch's memory is the KV cache: 144 KiB per token for
this model, for every prompt and generated token of every sequence, up to
max_new_tokens. A fixed batch of 32 sequences with long prompts needs more
than the 16 GB GPU holds alongside the 7.5 GiB of weights. Under WSL2 that does
not fail: the Windows driver backs the overflow with system RAM over PCIe
("sysmem fallback") and generation runs about 10x slower with no error. The
first M2 baseline run hit exactly this (25 tokens/s instead of about 250).
Three defences:
- batches are sized by a token budget, sequences x (longest prompt in the
  batch + max_new_tokens) <= max_batch_tokens, instead of a fixed count;
- scripts/evaluate.py caps the process's share of GPU memory, so overflow
  raises an out-of-memory error instead of spilling;
- a batch that still runs out of memory is split in half and retried.
"""

from __future__ import annotations

import gc
import time

import torch

from rlvr_fin.prompts import build_messages
from rlvr_fin.scoring import score


# The completion budget, for evaluation and (at M4) the GRPO rollouts alike. It
# was 512, TRL's default; the first baseline showed correct derived-figure
# reasoning running to 511 tokens and 41 answers cut off before their Answer
# line, so it is 1024.
MAX_NEW_TOKENS = 1024


def generation_kwargs(greedy: bool, k: int, max_new_tokens: int) -> dict:
    kwargs = dict(max_new_tokens=max_new_tokens, num_return_sequences=k)
    if greedy:
        kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    else:
        # Unmodified temperature-1 sampling: no top-k or nucleus truncation, so
        # samples come from the model's own distribution, as in GRPO.
        kwargs.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
    return kwargs


def _plan_batches(order: list[int], lengths: list[int], k: int, max_new_tokens: int,
                  max_batch_tokens: int, max_sequences: int) -> list[list[int]]:
    """Group items (already sorted by prompt length) into batches whose KV-cache
    footprint, sequences x (longest prompt + max_new_tokens), fits the budget."""
    batches, cur, cur_max = [], [], 0
    for i in order:
        new_max = max(cur_max, lengths[i])
        n_seq = (len(cur) + 1) * k
        if cur and (n_seq * (new_max + max_new_tokens) > max_batch_tokens
                    or n_seq > max_sequences):
            batches.append(cur)
            cur, new_max = [], lengths[i]
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def _generate_batch(model, tokenizer, prompts: list[str], kwargs: dict,
                    executed: list[int] | None = None) -> list[list[int]]:
    """Completion token ids for each prompt (k per prompt, in order). On an
    out-of-memory error the batch is split in half and each half retried. The
    retry happens after the except block has finished: inside it, the
    exception's traceback would still hold the failed attempt's GPU memory."""
    oom = False
    try:
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, **kwargs)
        ids = out[:, enc["input_ids"].shape[1]:].tolist()
        del enc, out
        if executed is not None:
            executed.append(len(prompts))  # the batch shapes that actually ran
        return ids
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
        oom = True
    if oom:
        gc.collect()
        torch.cuda.empty_cache()
        half = len(prompts) // 2
        print(f"    out of memory on {len(prompts)} prompts; retrying as {half} + "
              f"{len(prompts) - half}", flush=True)
        return (_generate_batch(model, tokenizer, prompts[:half], kwargs, executed)
                + _generate_batch(model, tokenizer, prompts[half:], kwargs, executed))
    raise AssertionError("unreachable")


def stop_token_ids(model, tokenizer) -> set[int]:
    """Every token that ends generation. Qwen3's generation config stops on both
    <|im_end|> (the tokenizer's eos) and <|endoftext|> (also the pad token).
    TRL uses the same set to decide which completions were truncated."""
    ids = {tokenizer.eos_token_id}
    cfg = model.generation_config.eos_token_id
    ids |= set(cfg) if isinstance(cfg, (list, tuple)) else {cfg}
    return {i for i in ids if i is not None}


@torch.no_grad()
def generate(model, tokenizer, items: list[dict], *, k: int = 1, greedy: bool = True,
             batch_sequences: int = 32, max_batch_tokens: int = 32_768,
             max_new_tokens: int = MAX_NEW_TOKENS, seed: int = 0, log_every: int = 10,
             release_cache: bool = True, executed: list[int] | None = None) -> list[dict]:
    """Returns one record per (item, sample) with the completion and its score.
    batch_sequences caps the sequences per batch; max_batch_tokens caps its
    KV-cache footprint (see the module docstring). If given, executed receives
    the prompt count of every batch that ran, out-of-memory splits included."""
    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(build_messages(it["table"], it["question"]),
                                      tokenize=False, add_generation_prompt=True)
        for it in items
    ]
    lengths = [len(x) for x in tokenizer(prompts)["input_ids"]]
    order = sorted(range(len(items)), key=lambda i: lengths[i])
    batches = _plan_batches(order, lengths, k, max_new_tokens, max_batch_tokens,
                            batch_sequences)
    kwargs = generation_kwargs(greedy, k, max_new_tokens)
    stops = stop_token_ids(model, tokenizer)
    records = []
    t_start = t_window = time.perf_counter()
    window_tokens, done = 0, 0
    torch.cuda.reset_peak_memory_stats()
    for b, idx in enumerate(batches):
        torch.manual_seed(seed + b)
        completions = _generate_batch(model, tokenizer, [prompts[i] for i in idx], kwargs, executed)
        for row, ids in enumerate(completions):
            item = items[idx[row // k]]
            end = next((j for j, t in enumerate(ids) if t in stops), None)
            finished = end is not None
            n_tokens = end + 1 if finished else len(ids)  # counts the stop token
            text = tokenizer.decode(ids[:n_tokens], skip_special_tokens=True)
            rec = {
                "id": item["id"], "split": item["split"], "family": item["family"],
                "sample": row % k, "completion": text, "n_tokens": n_tokens,
                "truncated": not finished,
            }
            rec.update(score(text, item["answer"], item["answer_rounded"], item["decimals"],
                             item["unit"], item.get("distractors"), truncated=not finished))
            records.append(rec)
            window_tokens += n_tokens
        done += len(idx)
        if release_cache:
            torch.cuda.empty_cache()
        if log_every and ((b + 1) % log_every == 0 or b + 1 == len(batches)):
            now = time.perf_counter()
            gib = 2**30
            print(f"  {done}/{len(items)} items (batch {b + 1}/{len(batches)}), "
                  f"{now - t_start:.0f}s, {window_tokens / (now - t_window):.0f} tok/s, "
                  f"peak reserved {torch.cuda.max_memory_reserved() / gib:.2f} GiB, "
                  f"peak allocated {torch.cuda.max_memory_allocated() / gib:.2f} GiB",
                  flush=True)
            t_window, window_tokens = now, 0
            torch.cuda.reset_peak_memory_stats()
    return records
