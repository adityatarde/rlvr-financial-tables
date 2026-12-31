# RL with verifiable rewards vs. supervised fine-tuning on financial-table reasoning

> **Status: in progress.** Started December 2026. The evaluation instrument and the zero-shot baseline are done (M2). Nothing has been trained yet. The experimental design was written before any training run: [docs/design.md](docs/design.md). Progress is logged in [docs/build-log.md](docs/build-log.md).

## The question

On numeric reasoning over financial tables, does RL post-training with a verifiable reward beat supervised fine-tuning, and what does it break?

A *verifiable reward* is computed by checking the model's answer in code. No human and no judge model is involved. The setup is usually called RLVR (reinforcement learning with verifiable rewards). The algorithm used here is GRPO (Group Relative Policy Optimization).

## Method

1. **Synthetic data with known answers.** A generator builds financial tables as text (income statements, balance sheets, multi-period comparisons) and writes questions from templates: lookup, ratio and arithmetic, period-over-period change, multi-step. The code that builds the table also computes the exact answer.
2. **Held out by construction.** Test sets differ from the training set by question template, by number range and by question type (some types are never trained on), so the test measures generalization and not memory of the generator. A slice of a public financial-QA benchmark is the outside check.
3. **One evaluation harness for every model.** Relaxed and strict numeric matching, accuracy per question type, a failure taxonomy (wrong cell, wrong operation, arithmetic slip, scale or unit error, format), and several training seeds with the variance reported.
4. **Four models from one base.** Zero-shot base, SFT with LoRA, GRPO from the base, and GRPO after SFT. For the RL runs: training reward against held-out accuracy, KL divergence from the reference model, output length, and a deliberate hunt for reward hacking.

## Results

Accuracy in percent with a 95% Wilson interval. On the synthetic splits, correct means the right value at the precision the question asks for, which is also the GRPO reward. FinQA questions state no precision, so there correct means within 1% of the gold or equal to the benchmark's displayed answer. Extra decimals and the fraction form of a percent are accepted; the stricter score that also requires the requested form is within 0.2 points on every split and is in the full summary. Greedy decoding, one answer per item, 1,000 items per synthetic split and 200 FinQA items. Only measured numbers go in this table.

| Model | In-distribution | Held-out templates | Held-out number ranges | Held-out question types | FinQA slice |
|---|---|---|---|---|---|
| Base, zero-shot | 91.5 [89.6, 93.1] | 88.8 [86.7, 90.6] | 89.7 [87.7, 91.4] | 70.4 [67.5, 73.1] | 77.0 [70.7, 82.3] |
| SFT (LoRA) | | | | | |
| GRPO from base | | | | | |
| GRPO after SFT | | | | | |

The base row is one greedy run with no sampling and no training, so it has no seed variance. Trained rows will be averaged over training seeds. Full tables, per-family accuracy and figures: [results/m2/summary.md](results/m2/summary.md).

### What the baseline says

- **Most wrong answers are close, and the slip is arithmetic.** Of the 596 wrong answers on the synthetic splits, 272 (46%) are near misses: within 1% of the gold, wrong at the requested precision, and matching no known wrong method. In 248 of those, the unrounded value the model wrote before rounding was already wrong, usually in the third or fourth significant digit of a long division, or of a square or cube root for CAGR (1,923 / 6,279 written as 0.3065 instead of 0.3063). In 230 of the 248, more digits were not needed: the correct value written to the same length rounds to the right answer. Only 15 reached the right value and lost it by rounding twice (a CAGR of -7.245% written as -7.25%, then answered as -7.3 instead of -7.2). Of the 163 wrong answers with no label, 91 are within 5% of the gold. On the margin-change questions, the ones checked are the same division slip: a margin change is a small difference between two large percentages, so a slip in either margin (2,361 / 4,687 written as 0.4999 instead of 0.5037) moves the answer far outside the 1% band. Breakdown: [results/m2/error_analysis.json](results/m2/error_analysis.json).
- **The main systematic method error is treating interest as an operating cost.** 90 of the 95 wrong-cell answers are on operating-income or operating-margin questions. By keyword match, checked by hand on a sample, 56 read income before taxes as operating income and 23 more rebuilt operating income and subtracted interest expense. Two completions state that interest is not an operating item, then deduct it anyway.
- **The two question types held out from training are much harder for the base model.** CAGR scores 70.0% and the change in a margin in percentage points 70.9%, against 91.5% in distribution. The base model is untrained, so this gap is difficulty (a root, or two margins and a difference), not novelty. It is the bar the trained models' generalization will be judged against. New phrasings score 2.7 points lower (p about 0.04) and numbers 1,000 times larger 1.8 points lower (within noise, p about 0.17). (On percent-change questions the reward would also pay for rounding inputs to 0.1 million on 94-100% of number-range items, against 12.4% on the training split, because rounding a large number loses almost nothing. The base model copies full inputs, but a trained model might learn to round; see the limitations.)
- **Little room for GRPO as the data stands.** Sampling 8 answers per prompt at temperature 1.0 on 200 validation items, 81.5% of prompts are right 8 times out of 8 and 5.0% are wrong 8 times out of 8. A group whose answers all get the same reward has zero advantage and gives no policy-gradient signal, so only 13.5% of prompts would teach GRPO anything at these settings. pass@1 is 88.4% and pass@8 95.0%.

![Accuracy by split](results/m2/figures/fig1_accuracy_by_split.png)

![Per-item success over 8 samples](results/m2/figures/fig3_per_item_success_val.png)

## Milestones

- [x] M1 Environment and a zero-shot baseline running locally
- [x] M2 Data generator, evaluation harness, baseline table
- [ ] M3 SFT result
- [ ] M4 GRPO learning: training reward and held-out accuracy both rising
- [ ] M5 Four-way comparison and reward-hacking analysis
- [ ] M6 Write-up; adapters and dataset released on the Hugging Face Hub
- [ ] M7 Evaluation task or scorer contributed upstream

## Stack

`Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) as the base model, 4-bit QLoRA adapters, Hugging Face TRL for SFT and GRPO, the project's own batched Hugging Face runner for evaluation (Inspect AI was the plan; the change and its reason are in the design change log), and the FinQA public test set as the outside check. The reasons are in [docs/design.md](docs/design.md#10-stack).

## Reproducing

Tested on Windows 11 with WSL2 (Ubuntu 24.04) and one RTX 4090 Laptop GPU with 16 GB. Any Linux machine with a recent NVIDIA driver should work. No CUDA toolkit is needed, because the PyTorch wheels bundle the CUDA runtime.

```bash
git clone https://github.com/adityatarde/rlvr-financial-tables.git
cd rlvr-financial-tables
bash scripts/setup_wsl.sh        # installs uv, the pinned environment (uv.lock), checks the GPU
source scripts/wsl_env.sh        # per shell: environment, model cache and output locations
uv run python scripts/zero_shot_demo.py
```

The demo prints the exact prompt after the chat template is applied, how numbers are tokenized, the greedy answer, and a group of eight sampled answers. Reference output is in [results/m1/](results/m1/).

To rebuild the baseline (about two hours on the laptop GPU):

```bash
uv run python scripts/make_dataset.py           # regenerates data/generated deterministically
uv run python scripts/evaluate.py --out results/m2 \
  --greedy test_id test_template test_range test_type finqa \
  --sampled val --k 8 --sampled-limit 200
uv run python scripts/report.py results/m2 --label "Qwen3-4B-Instruct-2507, zero-shot"
uv run python scripts/analyze_errors.py results/m2
uv run python scripts/audit_wrong_methods.py     # how many unlisted wrong methods the reward would pay
uv run pytest
```

FinQA is downloaded at a pinned commit and checked by hash. Model completions on FinQA restate its text, so they are not committed; completions on the synthetic splits are in `results/m2/completions/`.

On WSL, keep the virtual environment and the model cache on the Linux disk. `scripts/wsl_env.sh` does this. Reading multi-gigabyte weights from `/mnt/c` is slow.

## Limitations known before any result

- The training data is synthetic. A gain on generated tables is not a gain on real filings. Any transfer claim rests on the public benchmark slice.
- The public benchmarks in this area are several years old, so a current base model has probably seen them in pretraining. The outside check can show whether training transfers. It cannot certify absolute capability.
- One small base model on one consumer GPU. The result may not hold for larger models.
- The reward rejects only the wrong methods it knows about. The generator drops any item where a listed wrong method would be paid, and an audit of 22 further plausible wrong methods finds them paid on at most 2 items per 1,000-item test split ([results/m2/residual_wrong_methods.csv](results/m2/residual_wrong_methods.csv)). The same rule removes most very small changes and growth rates (below about 3-4%), where right and wrong methods round to the same answer, so those regimes are not measured.
- The number-range test is slightly easier for one habit. On the two percent-change families, rounding inputs to 0.1 million is paid on 12.4% of training items and on 94-100% of test_range items, where numbers are 1,000 times larger and that rounding loses almost nothing. The base model does not round its inputs, but a trained model that learns to would lose less on test_range than in training. Whether that happens is checked after training.
- A time-boxed project: few seeds, a small hyperparameter search. Variance is reported so the reader can judge.

## License

Code: [MIT](LICENSE). The dataset and the adapters will state their own licenses on the Hugging Face Hub.

The outside check uses the FinQA test set: Zhiyu Chen et al., "FinQA: A Dataset of Numerical Reasoning over Financial Data", EMNLP 2021 ([github.com/czyssrs/FinQA](https://github.com/czyssrs/FinQA), MIT License, Copyright 2021 Zhiyu Chen). It is downloaded at evaluation time from commit `0f16e28` and verified by checksum. This repository stores no FinQA text, only item ids and audit categories ([data/finqa_audit.json](data/finqa_audit.json), [data/finqa_slice_ids.json](data/finqa_slice_ids.json)).
