# RL with verifiable rewards vs. supervised fine-tuning on financial-table reasoning

> **Status: in progress.** Started December 2026. Nothing has been trained yet, so there are no results below, only the plan they will be measured against. The experimental design was written before any training run: [docs/design.md](docs/design.md). Progress is logged in [docs/build-log.md](docs/build-log.md).

## The question

On numeric reasoning over financial tables, does RL post-training with a verifiable reward beat supervised fine-tuning, and what does it break?

A *verifiable reward* is computed by checking the model's answer in code. No human and no judge model is involved. The setup is usually called RLVR (reinforcement learning with verifiable rewards). The algorithm used here is GRPO (Group Relative Policy Optimization).

## Method

1. **Synthetic data with known answers.** A generator builds financial tables as text (income statements, balance sheets, multi-period comparisons) and writes questions from templates: lookup, ratio and arithmetic, period-over-period change, multi-step. The code that builds the table also computes the exact answer.
2. **Held out by construction.** Test sets differ from the training set by question template, by number range and by question type (some types are never trained on), so the test measures generalization and not memory of the generator. A slice of a public financial-QA benchmark is the outside check.
3. **One evaluation harness for every model.** Relaxed and strict numeric matching, accuracy per question type, a failure taxonomy (wrong cell, wrong operation, arithmetic slip, scale or unit error, format), and several training seeds with the variance reported.
4. **Four models from one base.** Zero-shot base, SFT with LoRA, GRPO from the base, and GRPO after SFT. For the RL runs: training reward against held-out accuracy, KL divergence from the reference model, output length, and a deliberate hunt for reward hacking.

## Results

None yet. This table is filled in only with measured numbers.

| Model | In-distribution | Held-out templates | Held-out number ranges | Held-out question types | Public benchmark slice |
|---|---|---|---|---|---|
| Base, zero-shot | | | | | |
| SFT (LoRA) | | | | | |
| GRPO from base | | | | | |
| GRPO after SFT | | | | | |

Cells will hold accuracy with a 95% confidence interval, averaged over training seeds.

## Milestones

- [x] M1 Environment and a zero-shot baseline running locally
- [ ] M2 Data generator, evaluation harness, baseline table
- [ ] M3 SFT result
- [ ] M4 GRPO learning: training reward and held-out accuracy both rising
- [ ] M5 Four-way comparison and reward-hacking analysis
- [ ] M6 Write-up; adapters and dataset released on the Hugging Face Hub
- [ ] M7 Evaluation task or scorer contributed upstream

## Stack

`Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) as the base model, 4-bit QLoRA adapters, Hugging Face TRL for SFT and GRPO, Inspect AI for evaluation, and the FinQA public test set as the outside check. The reasons are in [docs/design.md](docs/design.md#10-stack).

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

On WSL, keep the virtual environment and the model cache on the Linux disk. `scripts/wsl_env.sh` does this. Reading multi-gigabyte weights from `/mnt/c` is slow.

## Limitations known before any result

- The training data is synthetic. A gain on generated tables is not a gain on real filings. Any transfer claim rests on the public benchmark slice.
- The public benchmarks in this area are several years old, so a current base model has probably seen them in pretraining. The outside check can show whether training transfers. It cannot certify absolute capability.
- One small base model on one consumer GPU. The result may not hold for larger models.
- A time-boxed project: few seeds, a small hyperparameter search. Variance is reported so the reader can judge.

## License

Code: [MIT](LICENSE). The dataset and the adapters will state their own licenses on the Hugging Face Hub.
