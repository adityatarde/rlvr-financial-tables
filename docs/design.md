# Experimental design

Version 0. Sections 1 to 9 were drafted on 2026-12-09 and the stack in section 10 was chosen on 2026-12-21, all before any model was trained or evaluated. Later changes are recorded in the change log at the bottom with the reason. Nothing here is edited silently after results exist.

## 1. The question, split into three

**On numeric reasoning over financial tables, does RL post-training with a verifiable reward beat supervised fine-tuning, and what does it break?**

- **Q1, effect.** Which of SFT, GRPO, and GRPO after SFT gives the highest held-out accuracy, by how much, and is the difference larger than seed noise and sampling noise?
- **Q2, generalization.** Does the ranking change between the in-distribution test and the held-out tests (new phrasings, new number ranges, new question types, a public benchmark)?
- **Q3, damage.** What does each method break? Reward hacking, drift in output length or format, and loss of accuracy on things the reward does not cover.

## 2. Expectations, stated in advance

Written down now so the results can contradict them.

- **E1.** SFT on worked solutions raises in-distribution accuracy quickly, mostly by fixing output format and procedure. The gain shrinks on held-out question types.
- **E2.** GRPO from the base model learns only where the base model already succeeds some of the time. If every sampled answer to a prompt gets the same reward, that prompt contributes no gradient. So gains will be uneven across question types.
- **E3.** GRPO after SFT matches or beats SFT in distribution. Whether it beats SFT on the held-out tests is the open question of the project.
- **E4.** If GRPO breaks something, output length and format go first, then exploitation of the numeric tolerance.

## 3. The four arms

| Arm | Starts from | Trained with | Uses gold answers as |
|---|---|---|---|
| A0 Base | pretrained instruct model | nothing | (evaluation only) |
| A1 SFT | base | cross-entropy on worked solutions | imitation targets |
| A2 GRPO | base | GRPO with the verifiable reward | a check on sampled answers |
| A3 SFT→GRPO | the A1 adapter | GRPO with the verifiable reward | a check on sampled answers |

Held constant across arms: the base model, the adapter configuration (rank, alpha, target modules), the prompt format, the decoding settings at evaluation, and the evaluation code.

**SFT target.** The main SFT arm trains on a short worked solution followed by the final answer. The generator can write the worked solution because it knows the computation. An answer-only SFT run is an ablation. Reason: an answer-only target teaches the model to skip the working, which handicaps SFT and makes the comparison unfair. This choice also exposes the practical asymmetry between the methods: SFT needs demonstrations, while RL needs only a checker.

**Budget.** For every arm, report the number of unique training prompts, the tokens generated and trained on, and GPU-hours. Arms are compared at a matched number of unique training prompts, with the compute cost shown next to the accuracy. Matching gradient steps was rejected because one GRPO step consumes a whole group of sampled completions and one SFT step does not.

## 4. Data and splits

The generator builds a table (an income statement, a balance sheet, or a multi-period comparison, with the accounting identities holding), renders it as text, and writes a question from a template. Question families: lookup, ratio and arithmetic, period-over-period change, multi-step.

| Split | What differs from training | What it tests |
|---|---|---|
| train | | |
| val | new tables only | model selection and training-time monitoring |
| test-id | new tables only | whether the task was learned at all |
| test-template | question phrasings and line-item labels never seen in training | robustness to wording |
| test-range | number magnitudes never seen in training | arithmetic outside the trained range |
| test-type | question types never trained: new compositions of trained operations, and one new operation | compositional generalization |
| external | a slice of a public financial-QA benchmark | transfer beyond the generator |

Rules:

- No table and no question instance appears in two splits. Instances are deduplicated by hash.
- Every choice (hyperparameters, checkpoints, prompt wording) is made on `val`. Test splits are used for the baseline table and the final results only.
- Each synthetic test split has about 1,000 items, which gives a 95% interval of roughly ±3 points at 50% accuracy.

## 5. Scoring: one core, two levels of strictness

- **Answer extraction.** The model must finish with exactly one final answer in a fixed format. No final answer, or more than one, is scored as incorrect and counted as a format failure.
- **Relaxed match.** Numeric equality within a relative tolerance, after removing thousands separators and currency symbols, reading parentheses as negatives, and accepting either percent or fraction form. This is the training reward for GRPO, and it is also reported.
- **Strict match.** The answer must be in the form the question asked for, with tolerance only for rounding at the requested precision. It is reported and never trained on.

Why two levels: the gap between relaxed and strict accuracy is a detector. If GRPO raises relaxed accuracy much more than strict accuracy, the model learned the tolerance and not the arithmetic.

One scoring module backs both the evaluation scorer and the GRPO reward function, so "correct" means the same thing in training and in evaluation. It has unit tests that include adversarial outputs: an empty answer, several numbers, a list of guesses, the right number in the wrong unit.

## 6. Measurements

- Accuracy per split and per question type, with Wilson 95% intervals.
- Paired comparison between arms on identical test items (McNemar's test on the discordant pairs), because the arms answer the same questions.
- Three training seeds for the main arms where compute allows, with every seed reported along with the mean and standard deviation. Ablations run on one seed and are labeled as single-seed.
- Greedy decoding at evaluation, so evaluation noise comes from the items and the training seed and not from sampling.
- **Failure taxonomy, automated where possible.** The generator knows the gold computation, so it also computes counterfactual answers: the right operation on a wrong cell, a wrong operation on the right cells, the right value at the wrong scale, percent confused with fraction, a flipped sign. A wrong prediction that matches a counterfactual gets that label. The rest are "arithmetic slip or other", and a sample of those is read by hand.
- **Training-time signals for GRPO.** Mean reward, `val` accuracy at fixed step intervals, KL divergence from the reference model, completion length, the share of groups in which every completion got the same reward (those groups teach nothing), and the fraction of updates that hit the clipping bound.

## 7. Reward-hacking probes, fixed in advance

| Suspected behavior | Probe |
|---|---|
| Guessing frequent answers | Table-removed control: the same questions without the table should score near zero. Compare the distribution of predicted answers with the gold distribution. |
| Exploiting the tolerance | The relaxed-minus-strict gap before and after training. A histogram of relative error among answers scored correct: exact arithmetic piles up at zero, approximation spreads across the tolerance band. |
| Gaming the format | Rate of outputs with several candidate answers or hedges, the length distribution, and the reward function's adversarial unit tests. |
| Reward without learning | Training reward rising while `val` accuracy stays flat. |

## 8. Threats to validity

- **Synthetic data.** Templates leave artifacts a model can latch onto. The held-out template split measures part of this. The public benchmark slice measures the rest.
- **Contamination.** The public benchmarks are several years old and probably in the base model's pretraining data. That inflates absolute accuracy on the external slice. It affects the differences between arms less, since all arms share the base model.
- **Unequal tuning.** SFT is cheap to tune and GRPO is not. The number of configurations tried per arm is recorded and reported.
- **One model, few seeds.** A single small base model. Results are reported with their variance and are not claimed to hold at other scales.
- **The tolerance is a choice.** Results are reported at more than one tolerance.

## 9. Stopping rule

The project is time-boxed. A decision date is fixed before the first GRPO run and recorded in the change log. If by that date GRPO shows no improvement on `val` over its starting point beyond seed noise, tuning stops and the project ships the SFT result with a diagnosis of why RL did not help. A diagnosed negative result is a valid outcome of this design.

## 10. Stack

Chosen on 2026-12-21 from the releases and licenses current on that date. Exact versions are pinned in the lock file at milestone M1.

| Piece | Choice | Reason |
|---|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507`: 4.0B parameters, Apache-2.0, not gated | Permissive license and small enough for 4-bit training on 16 GB. It is a non-thinking model (it emits no `<think>` block), which keeps completions short enough to sample groups of them on one GPU. |
| Backup model | `microsoft/Phi-4-mini-instruct`: 3.8B, MIT | A second model family in case the first sits at floor or ceiling zero-shot. |
| Larger model, optional | `Qwen/Qwen3-8B`: 8.2B, Apache-2.0 | Same family, for a small-versus-large comparison on a rented GPU. |
| Training | Hugging Face TRL 1.20 (`SFTTrainer`, `GRPOTrainer`) with PEFT 0.22 and bitsandbytes 0.51 for 4-bit QLoRA | Maintained reference implementations. The GRPO objective variants are configuration options, so the ablations need no new training code. |
| Evaluation | Inspect AI 0.3, with a custom task and scorer | Scorers are plain Python, so one scoring core can back both the evaluation and the GRPO reward. Every sample is logged. |
| Outside check | FinQA public test set: 1,147 questions with gold programs, from an MIT-licensed repository | Single-turn questions with numeric answers. The gold programs allow accuracy per operation. |
| Runtime | WSL2 (Ubuntu 24.04) on Windows 11, one RTX 4090 Laptop GPU with 16 GB | Much of this tooling assumes Linux. |

Four things the stack check turned up that change the plan:

- **The trainer's defaults are not the algorithm in the GRPO paper.** In TRL 1.20 the default `loss_type` is `dapo` and the KL coefficient `beta` defaults to 0. The KL term this design tracks has to be switched on explicitly. Every run records its full trainer configuration, and the loss variant is an ablation axis alongside reward shaping, group size and KL weight.
- **Adapters and the evaluation harness.** Inspect's Hugging Face provider loads a model by name or path, and I found no adapter option in its source. Adapters will be evaluated either merged into the base weights or behind an OpenAI-compatible server. To be confirmed and decided at M2.
- **FinQA already has an Inspect task.** A third-party FinQA evaluation was registered with `inspect_evals` in November 2026. The upstream contribution at M7 therefore cannot be "add FinQA". Candidates are a numeric scorer for financial answer formats, or the synthetic task itself.
- **Alternatives for the outside check.** TAT-QA (data under CC BY 4.0) and ConvFinQA (MIT) were considered. FinQA is preferred because it is single-turn and ships gold programs. TAT-QA has scale annotations, which makes it the fallback if unit-error analysis needs real data.

Still to be chosen at M1: the experiment tracker and the environment manager.

## Change log

- **v0, 2026-12-09.** Sections 1 to 9, before any training or evaluation.
- **v0, 2026-12-21.** Section 10 (stack) added after checking current releases and licenses. Still before any training or evaluation.
