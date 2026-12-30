# Build log

The lab notebook for this project. One short entry per milestone: what was done, why, the number, what surprised me, what comes next. Negative results are logged like any other. Newest entry first.

## 2026-12-29 · M1: environment and first zero-shot run

- **Done.** Built a pinned environment in WSL2: uv, PyTorch 2.16 with its bundled CUDA 13.2 runtime, transformers 5.27, TRL 1.21, PEFT 0.22, bitsandbytes 0.51. Ran `Qwen3-4B-Instruct-2507` zero-shot on one gross-profit-growth question, greedy and with a sampled group of 8.
- **Why.** Before any data or training, confirm what the model actually sees (the rendered chat template), how it tokenizes numbers, and how it behaves when sampled the way GRPO samples.
- **Number.** Greedy answer correct (15.7). **8 of 8** sampled answers correct. 283 tokens per answer, 22 tokens/s greedy, a group of 8 in 11 to 12.5 s, 8.0 GiB peak memory in bf16.
- **Surprised me.** 8 of 8 means this item gives GRPO no learning signal at all: every advantage in the group is zero. A simple two-step question is already at the ceiling for this model, so difficulty in the generator has to come from more steps, distractor rows and less common operations. Also, transformers 5 swaps some layers for kernels it downloads from the Hugging Face Hub, by default. I turned that off so the code that runs is the code in the lock file.
- **Group cost.** Swept groups of 1 to 32 answers (`scripts/m1_group_sweep.py`, figures in `results/m1/figures/`). A group of 8 takes 10.8 s against 8.6 s for one answer, and throughput grows from 29 to 469 tokens/s, because decoding is memory-bandwidth-bound. Memory growth matches a KV-cache estimate of 144 KiB per token to within about 3% (1.96 GiB predicted, 2.02 GiB measured at G = 32). All 189 sampled answers were correct; completions ran 198 to 303 tokens against a 512 cap, so none were truncated.
- **Next.** M2: the data generator with held-out splits, the scorer, and a baseline table that reports per-prompt success over 8 samples, not only greedy accuracy.

## 2026-12-21 · Repository, experimental design, stack check

- **Done.** Set up the repository (license, ignore rules, LF line endings for a Windows and WSL2 workflow), wrote the README as the abstract-to-be, and wrote the experimental design before any training run: the four arms, the held-out splits, the two-level scoring, and the reward-hacking probes.
- **Why.** Fixing the comparison and the probes in advance means the results cannot quietly reshape the question.
- **Number.** Nothing measured yet. Facts checked for the plan: 16 GB of VRAM visible from WSL2, a 4.0B-parameter Apache-2.0 base model, and 1,147 questions in the FinQA public test set.
- **Surprised me.** The current GRPO trainer in TRL does not default to the algorithm in the GRPO paper. The default loss is the DAPO variant and the KL term is off. "I ran GRPO with defaults" would have described a different objective from the one I planned to study.
- **Also.** A FinQA task for Inspect was registered by someone else last month, so the upstream contribution has to be something other than "add FinQA".
- **Next.** M1: build the environment in WSL2, download the base model, and run zero-shot inference with the correct chat template.
