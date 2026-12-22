# Build log

The lab notebook for this project. One short entry per milestone: what was done, why, the number, what surprised me, what comes next. Negative results are logged like any other. Newest entry first.

## 2026-12-21 · Repository, experimental design, stack check

- **Done.** Set up the repository (license, ignore rules, LF line endings for a Windows and WSL2 workflow), wrote the README as the abstract-to-be, and wrote the experimental design before any training run: the four arms, the held-out splits, the two-level scoring, and the reward-hacking probes.
- **Why.** Fixing the comparison and the probes in advance means the results cannot quietly reshape the question.
- **Number.** Nothing measured yet. Facts checked for the plan: 16 GB of VRAM visible from WSL2, a 4.0B-parameter Apache-2.0 base model, and 1,147 questions in the FinQA public test set.
- **Surprised me.** The current GRPO trainer in TRL does not default to the algorithm in the GRPO paper. The default loss is the DAPO variant and the KL term is off. "I ran GRPO with defaults" would have described a different objective from the one I planned to study.
- **Also.** A FinQA task for Inspect was registered by someone else last month, so the upstream contribution has to be something other than "add FinQA".
- **Next.** M1: build the environment in WSL2, download the base model, and run zero-shot inference with the correct chat template.
