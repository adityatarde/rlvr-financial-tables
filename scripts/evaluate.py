"""Evaluate a model on generated splits and the FinQA slice.

    uv run python scripts/evaluate.py --out results/m2 \
        --greedy test_id test_template test_range test_type finqa \
        --sampled val --k 8 --sampled-limit 200

For each requested split this writes results/<run>/completions/<split>_<mode>.jsonl.gz
(every completion with its parsed answer and score), which report.py summarizes,
and results/<run>/run_meta.json, which records how each file was produced: code
version, library versions, generation settings and batch plan. Greedy decoding
in bf16 can differ in a handful of answers between batch plans, so the plan is
part of the record.
"""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
import transformers

from rlvr_fin.evaluate import MAX_NEW_TOKENS, generate, generation_kwargs
from rlvr_fin.finqa import load_slice
from rlvr_fin.modeling import BASE_MODEL_ID, load_model, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def code_version() -> dict:
    """Read once at start-up, so the record describes the code this process
    loaded even if files are edited while a long split runs."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    src = b"".join(p.read_bytes() for p in sorted((ROOT / "src/rlvr_fin").glob("*.py")))
    status = git("status", "--porcelain", "--", "src", "scripts")
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": None if status is None else bool(status),  # None: could not check
            "src_sha256": hashlib.sha256(src).hexdigest()[:16],
            "script_sha256": sha(Path(__file__).resolve())}


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def load_items(split: str, limit: int | None, finqa_n: int,
               out_dir: Path) -> tuple[list[dict], dict]:
    """The items, and hashes of the exact bytes they were read from (taken at
    load time, so a file regenerated during a long split cannot be recorded)."""
    if split == "finqa":
        from rlvr_fin import finqa
        version = {"finqa_raw_sha256": finqa.SHA256[:16], "finqa_audit_sha256": sha(finqa.AUDIT),
                   "finqa_slice_ids_sha256": sha(finqa.SLICE_IDS)}
        items, stats = load_slice(n=finqa_n)
        # The slice is defined by ids, recorded here (ids only, no FinQA text),
        # so later milestones are compared on exactly the same items.
        write_atomic(out_dir / "finqa_slice.json", json.dumps(stats, indent=2))
        print(f"  finqa: { {k: v for k, v in stats.items() if k != 'ids'} }")
        return items, version
    raw = (ROOT / "data/generated" / f"{split}.jsonl").read_bytes()
    items = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    version = {"data_sha256": hashlib.sha256(raw).hexdigest()[:16]}
    return (items[:limit] if limit else items), version


def run(model, tokenizer, split, mode, k, limit, out_dir, args):
    path = out_dir / "completions" / f"{split}_{mode}.jsonl.gz"
    if args.skip_existing and path.exists():
        print(f"{split} {mode}: exists, skipped ({path})", flush=True)
        return None
    items, data_version = load_items(split, limit, args.finqa_n, out_dir)
    if not items:
        raise SystemExit(f"{split}: no items")
    greedy = mode == "greedy"
    print(f"{split} {mode}: {len(items)} items x {k}", flush=True)
    t0 = time.perf_counter()
    executed = []
    records = generate(model, tokenizer, items, k=k, greedy=greedy, batch_sequences=args.batch,
                       max_batch_tokens=args.batch_tokens, max_new_tokens=args.max_new_tokens,
                       seed=args.seed, executed=executed)
    secs = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # written whole, then renamed: never half a file
    with gzip.open(tmp, "wt") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)
    acc = sum(r["relaxed"] for r in records) / len(records)
    toks = sum(r["n_tokens"] for r in records)
    print(f"  done in {secs:.0f}s, {toks / secs:.0f} tok/s, relaxed acc {acc:.3f}", flush=True)
    return {"file": path.name, "split": split, "mode": mode, "items": len(items), "k": k,
            "seconds": round(secs, 1), "gen_tokens": toks,
            "generation_kwargs": generation_kwargs(greedy, k, args.max_new_tokens),
            "batch_sequences": args.batch, "max_batch_tokens": args.batch_tokens,
            "executed_batches": executed, "seed": args.seed, "code": args.code,
            "data": data_version, "model": args.model, "versions": args.versions,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE_MODEL_ID)
    p.add_argument("--out", required=True)
    p.add_argument("--greedy", nargs="*", default=[])
    p.add_argument("--greedy-limit", type=int, default=None)
    p.add_argument("--sampled", nargs="*", default=[])
    p.add_argument("--sampled-limit", type=int, default=200)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--batch", type=int, default=32, help="max sequences per batch")
    p.add_argument("--batch-tokens", type=int, default=32_768,
                   help="max KV-cache tokens per batch: sequences x (prompt + max new tokens)")
    p.add_argument("--finqa-n", type=int, default=200)
    # Cap on this process's share of GPU memory. Under WSL2, going past physical
    # memory does not fail; it spills to system RAM and runs ~10x slower (see
    # rlvr_fin/evaluate.py). The cap turns that into an out-of-memory error,
    # which the runner handles by splitting the batch.
    p.add_argument("--max-vram-fraction", type=float, default=0.85)
    p.add_argument("--skip-existing", action="store_true",
                   help="resume: skip splits whose completions file already exists")
    args = p.parse_args()

    args.code = code_version()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(args.max_vram_fraction)
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model)

    meta_path = out_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    args.versions = {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0)}
    # Per-file details (code, data, versions, batches) live in each run record;
    # these top-level fields describe the latest invocation only.
    meta.update({"latest_invocation": {"model": args.model, "versions": args.versions,
                                       "generation_config": model.generation_config.to_dict()}})
    jobs = [(split, "greedy", 1, args.greedy_limit) for split in args.greedy]
    jobs += [(split, "sampled", args.k, args.sampled_limit) for split in args.sampled]
    for split, mode, k, limit in jobs:
        rec = run(model, tokenizer, split, mode, k, limit, out_dir, args)
        if rec:
            meta["runs"] = [r for r in meta["runs"] if r["file"] != rec["file"]] + [rec]
            # Written after every split, so an interrupted run keeps its record.
            write_atomic(meta_path, json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
