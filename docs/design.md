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

*Superseded in part by change log v2 (2026-12-30): relaxed match is now the right value at the requested precision, not a tolerance band, and the tolerance-exploitation probe in section 7 moves to the old-band sensitivity row. The text below is the v0 plan.*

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
- **v1, 2026-12-29 (M1).** The lock file resolved TRL 1.21, not 1.20. I diffed the `GRPOConfig` defaults between the two and found them identical (`loss_type="dapo"`, `beta=0.0`, `num_generations=8`, `max_completion_length=512`), so section 10 stands. Environment manager: `uv` with a committed lock file. The experiment tracker is still open and will be chosen at M3, when there is a training curve to track. Transformers' Hub kernels are disabled in the shared model loader (`use_kernels=False`), because one needs a C compiler that the environment lacks and because code fetched at run time is not pinned by the lock file.
- **v1, 2026-12-29 (M2, before the baseline was run).**
  - **Evaluation runs on the project's own Hugging Face runner, not Inspect AI.** The baseline needs k sampled answers per prompt, batched, to measure per-prompt success, and later milestones need to evaluate LoRA adapters directly. The runner does both in about 100 lines (`src/rlvr_fin/evaluate.py`). The scorer is kept free of any framework so that an Inspect task can wrap it unchanged at M7. This settles the adapter question left open in section 10.
  - **Added to the measurements (section 6):** per-prompt success over 8 samples at temperature 1.0 on 200 `val` items, and pass@1 and pass@8 from the same samples. M1 found a prompt the model answers correctly 8 times out of 8, which gives GRPO no signal, so the share of such prompts has to be known before training. pass@k separates "RL sharpened existing ability" from "RL added ability".
  - **Splits made concrete (section 4).** train 5,000; val 500; test_id, test_template, test_range and test_type 1,000 each. test_range uses revenues 1,000 times larger than training. test_type is CAGR (an operation absent from training) and the percentage-point change in a margin (a new composition of trained operations). Items within 0.001 of a rounding boundary are rejected, because their gold answer depends on tiny arithmetic differences.
  - **Tolerance made concrete (section 5).** Relaxed match: within 1% relative error or half a unit of the requested precision, whichever is larger. Percent questions also accept the fraction form. Strict match: equal after half-up rounding at the requested precision.
  - **FinQA slice.** 200 items drawn with a fixed seed from the 1,026 usable test items. Items are excluded when the displayed answer and the gold program's result disagree (64), the answer is not numeric (20), cannot be parsed (26), or the sign is ambiguous (11).
  - **Generator fixes found in a 32-item smoke run, before the baseline.** The phrasing "growth rate from FY2022 to FY2024" was ambiguous (the model reasonably computed the annualized rate) and leaked the held-out CAGR type into training, so it now reads "total percentage growth". Two templates left the sign of the answer unstated and were reworded. Treating income before taxes as operating income was added to the wrong-cell distractors so that the taxonomy counts that error. The smoke-run numbers are not reported anywhere, and the baseline was generated and run after these fixes.
- **v2, 2026-12-30 (M2, after the first baseline attempt was discarded).** An adversarial review of the instrument ran on the first baseline's completions and found 38 issues (34 confirmed by a second reviewer); a review of the fixes found 20 more, a third review 22 more (1 major: a sign-flip in the parser), and a fourth 16 more (no reward exploit; the parser now fails closed, and four more wrong methods became distractors). Two FinQA slice items it questioned were re-read and kept (one a defensible reading, one a judgment call); both stay in the frozen slice. Everything below was changed before the baseline that is reported. The discarded runs are kept out of the repository (`outputs/`) and are reported only here.
  - **The reward is the right value at the requested precision.** Relaxed match is now: the prediction, rounded half-up to the requested decimals, equals the gold rounded the same way (percent questions also accept the fraction form). Reason: the 1%-or-half-unit band of v1 accepted real arithmetic slips (a thousands answer of 2,995 for 3,005) and, on 7.7% of training items, an answer built on a known wrong method. A reward that pays for a wrong method teaches it. Strict match differs from relaxed only in form now (no extra decimals, no fraction form). The v1 band survives, exactly as defined then, as a reported sensitivity row, "Old band", so the result can be compared with the discarded run: the first baseline scored 92.9% (test_id) and 93.1% (test_template) under the band, on the previous data. FinQA states no precision, so its match stays a 1% relative tolerance, plus the benchmark's own display answer.
  - **The tolerance-exploitation probe (section 7) changes.** The relaxed-minus-strict gap now measures only form. Tolerance exploitation is tracked instead by Old band minus Correct (near-misses the old reward would have paid for) and by the new `near_miss` failure label.
  - **Separability rule.** The generator now rejects any item where a precomputed wrong answer (wrong cell, wrong operation, wrong scale, wrong sign) earns the reward, or where the rounded gold is zero. Consequence, stated so it is not mistaken for a property of the model: the test sets under-represent very small changes (|change| < 2% falls from about 8% to about 1% of percent-change items) and contain no CAGR below about 2% and few below 4% (simple averaging sits above a small CAGR and continuous compounding below it, and both round to the same answer). CAGR accuracy therefore describes only growth rates large enough for the methods to differ.
  - **Stopping rule for the review cycle, and what is left.** Each review round found rarer wrong methods that the distractor list had missed (1-5% of a family each). After the fourth round the remaining slack was measured instead of chased: `scripts/audit_wrong_methods.py` regenerates every item with its hidden financials and checks 22 further plausible wrong methods (quick ratio for current ratio, median for mean, a margin over cost of revenue, CAGR from the second year, and so on). Items where one of them earns the reward: val 0/500, test_id 1/1,000, test_template 1/1,000, test_range 0/1,000, test_type 2/1,000, train 4/5,000 (`results/m2/residual_wrong_methods.csv`). The same audit checks approximations of the right method, which should be paid whenever the rounding loses nothing: rounding inputs to 0.1 million before a percent change is paid on about 10% of items at training scale and on 94-100% in test_range, where the numbers are 1,000 times larger. So a model that rounds its inputs loses less on test_range than in training; that asymmetry favours test_range and is stated wherever test_range is compared.
  - **Generator fixes.** The effective tax rate now varies by year and loss years book a tax benefit: with one fixed rate, tax, net income and pretax income had identical percent changes and were rejected by the separability rule almost only in test_range (1.4% of its percent-change items against 13.6% in train; now 27% against 29%). CAGR distractors gained the continuous-compounding rate, and margin-change distractors the change in every other margin. Distractors were also added for the summed and the mean yearly percent change over multi-year spans, gross-profit growth given for operating income, the change in profit over revenue given for a margin change, a margin over another year's revenue, operating income rebuilt with one expense missing (it earned the reward on 6 of 111 hidden-row margin-change items) and for the midpoint percent-change formula. Percent changes are asked only when both values are positive (a change from a provision of 113 to a benefit of (21) is not meaningful). Families are drawn first and rejection retries within the family, so rejection no longer skews the family mix. Lookups and changes ask for millions only when the value is at least 1 million, with that threshold scaled to each split's revenue range: a fixed threshold made 38% of test_range change questions unit conversions against 10% in training, which would have mixed a second difficulty into the number-range test (simulated shares are now 24.8% vs 23.5% for lookups, 11.9% vs 11.7% for changes).
  - **Prompt.** Two sentences added before any reported run: keep full precision in intermediate steps and round only the final answer; write a negative number with a leading minus sign. Intermediate rounding is a real error under this reward: rounding each margin to one decimal before subtracting gives the wrong margin change on 24.5% of test_type margin-change items, and rounding to one extra decimal first changes about 5% of golds. Failures of that kind are labelled `near_miss`, not excused.
  - **Generation cap 1,024 new tokens** (was 512 in the first attempt). Truncation is recorded per completion and labelled separately from format failures.
  - **Scorer.** Every dash character is read as a minus; "15,7" is two numbers, not 157; the parser fails closed: any sign it cannot place ("(-15.7)", "-(15.7)", an unclosed "(15.7 million)", a leading dash-and-space that may be a bullet, a positive number next to "decrease") is unparseable instead of guessed, while a minus survives currency codes, LaTeX wrappers and spacing ("-\$15.7", "-USD 15.7", "$-\text{15.7}$"); a percent sign rules out the fraction reading ("0.157%" is not 15.7%); a "Final Answer:" heading takes its number from the next line with a digit, unless an explicit Answer line follows; numbers too large to be answers are unusable instead of crashing the run. Failure labels: `rounding` now needs evidence in the completion (an unrounded value that rounds to the gold, written truncated), because 30 of 37 v1 `rounding` labels were arithmetic slips; `near_miss` (inside the old band, wrong at the requested precision) was added.
  - **FinQA slice.** Rendered from FinQA's original tables (`table_ori`), because the preprocessed tables had turned dashes into "2014"/"2013" and merged two-row headers. Usable items: 1,006 of 1,147 (excluded: labels disagree 67, decrease wording 33 because FinQA writes those golds with either sign, display unparseable 21, non-numeric 20). The slice is the first 200 non-excluded items of a seed-0 shuffle, and its ids are frozen in `data/finqa_slice_ids.json`, so later filter changes cannot swap items. Model completions on FinQA restate its text, so they are not committed. The first 260 drawn items were hand-audited against their question and source text; 24 were excluded (wrong gold program 9, ambiguous question 14, evidence missing 1) with every exclusion confirmed by a second reviewer (`data/finqa_audit.json`, ids and categories only).
  - **Runner.** Batches are sized by a KV-cache token budget and the process is capped at 85% of GPU memory, with a split-and-retry on out-of-memory. Reason: under WSL2, exceeding GPU memory does not fail but spills to system RAM, and the first attempt ran at about 25 tokens/s instead of about 230 for that reason. Each output file records the code version read at start-up, hashes of the script and the data, library versions and the batch shapes that actually ran.
- **v2, 2026-12-30 (M2, after the baseline).** No design change. One analysis was added after reading the results, so it is exploratory, not pre-registered: `scripts/analyze_errors.py` splits the `near_miss` label by the last unrounded value the completion wrote (wrong at its own precision, right but rounded twice, or not written), and counts wrong-cell answers on operating-income questions that used income before taxes or subtracted interest (`results/m2/error_analysis.json`). A review of the first version found it labelled double rounding from the final answer alone, which counted 26 wrong intermediates as double rounding; it now checks the written value first.
  - **Corrections to the v2 entry above, found when its numbers were re-derived from the final data.** These are the same measurements on the regenerated data, not design changes. Rounding each margin to one decimal before subtracting gives the wrong margin change on 28.5% of test_type margin-change items (135 of 474), not 24.5%; rounding to one extra decimal first changes 4.2% of golds. Rounding inputs to 0.1 million before a percent change is paid on 12.4% of percent-change items in train (7.5-11% in val, test_id and test_template), not "about 10%". The millions-question shares quoted for test_range were simulated; in the generated files they are 27.7% vs 23.7% (lookups) and 8.9% vs 13.2% (changes), differences within sampling noise at about 125 items per family. The smallest CAGR in test_type is 2.7% (24 of 526 below 4%).
