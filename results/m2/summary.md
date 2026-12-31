# Evaluation: Qwen3-4B-Instruct-2507, zero-shot

Accuracy in percent with a 95% Wilson interval. Greedy decoding, one answer per item. Correct = right value at the requested precision (the GRPO reward); Strict = also in the requested form; Old band = the discarded 1%-or-half-unit reward, sensitivity only. FinQA states no precision, so its Correct is a 1% relative match (or the benchmark's own display answer) and Strict does not apply.

| Split | n | Correct | Strict | Old band | Truncated | Format failures | Median tokens |
|---|---|---|---|---|---|---|---|
| In-distribution | 1000 | 91.5 [89.6, 93.1] | 91.4 [89.5, 93.0] | 97.6 | 0.0 | 0.0 | 204 |
| Held-out phrasing | 1000 | 88.8 [86.7, 90.6] | 88.8 [86.7, 90.6] | 96.0 | 0.0 | 0.0 | 206 |
| Held-out number range | 1000 | 89.7 [87.7, 91.4] | 89.5 [87.4, 91.3] | 94.8 | 0.2 | 0.2 | 251 |
| Held-out question types | 1000 | 70.4 [67.5, 73.1] | 70.2 [67.3, 73.0] | 80.6 | 1.4 | 0.0 | 358 |
| FinQA (real filings) | 200 | 77.0 [70.7, 82.3] | n/a | n/a | 6.0 | 1.5 | 245 |

## Accuracy by question family

| Split | Family | n | Correct | Strict | Truncated |
|---|---|---|---|---|---|
| In-distribution | average | 139 | 100.0 [97.3, 100.0] | 100.0 | 0.0 |
| In-distribution | change | 125 | 99.2 [95.6, 99.9] | 99.2 | 0.0 |
| In-distribution | derived_pct_change | 115 | 80.9 [72.7, 87.0] | 80.9 | 0.0 |
| In-distribution | lookup | 139 | 100.0 [97.3, 100.0] | 99.3 | 0.0 |
| In-distribution | margin | 125 | 88.8 [82.1, 93.2] | 88.8 | 0.0 |
| In-distribution | pct_change | 114 | 90.4 [83.5, 94.5] | 90.4 | 0.0 |
| In-distribution | ratio | 110 | 90.9 [84.1, 95.0] | 90.9 | 0.0 |
| In-distribution | share | 133 | 79.7 [72.1, 85.7] | 79.7 | 0.0 |
| Held-out phrasing | average | 123 | 97.6 [93.1, 99.2] | 97.6 | 0.0 |
| Held-out phrasing | change | 112 | 99.1 [95.1, 99.8] | 99.1 | 0.0 |
| Held-out phrasing | derived_pct_change | 111 | 64.0 [54.7, 72.3] | 64.0 | 0.0 |
| Held-out phrasing | lookup | 126 | 100.0 [97.0, 100.0] | 100.0 | 0.0 |
| Held-out phrasing | margin | 131 | 80.2 [72.5, 86.1] | 80.2 | 0.0 |
| Held-out phrasing | pct_change | 131 | 85.5 [78.5, 90.5] | 85.5 | 0.0 |
| Held-out phrasing | ratio | 122 | 97.5 [93.0, 99.2] | 97.5 | 0.0 |
| Held-out phrasing | share | 144 | 86.1 [79.5, 90.8] | 86.1 | 0.0 |
| Held-out number range | average | 129 | 96.9 [92.3, 98.8] | 96.9 | 0.0 |
| Held-out number range | change | 124 | 99.2 [95.6, 99.9] | 97.6 | 0.0 |
| Held-out number range | derived_pct_change | 135 | 61.5 [53.1, 69.3] | 61.5 | 1.5 |
| Held-out number range | lookup | 130 | 100.0 [97.1, 100.0] | 100.0 | 0.0 |
| Held-out number range | margin | 120 | 87.5 [80.4, 92.3] | 87.5 | 0.0 |
| Held-out number range | pct_change | 116 | 94.0 [88.1, 97.0] | 94.0 | 0.0 |
| Held-out number range | ratio | 123 | 93.5 [87.7, 96.7] | 93.5 | 0.0 |
| Held-out number range | share | 123 | 87.0 [79.9, 91.8] | 87.0 | 0.0 |
| Held-out question types | cagr | 526 | 70.0 [65.9, 73.7] | 70.0 | 1.9 |
| Held-out question types | margin_pp_change | 474 | 70.9 [66.6, 74.8] | 70.5 | 0.8 |

## What the wrong answers were

FinQA items have no precomputed wrong answers, so most FinQA failures can only be labelled other.

| Split | Wrong | truncated | format | sign | rounding | wrong_cell | wrong_operation | scale | decimal_dropped | ambiguous | near_miss | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| In-distribution | 85 | 0 | 0 | 1 | 0 | 19 | 0 | 0 | 0 | 0 | 61 | 4 |
| Held-out phrasing | 112 | 0 | 0 | 0 | 3 | 26 | 0 | 0 | 0 | 0 | 69 | 14 |
| Held-out number range | 103 | 2 | 2 | 1 | 4 | 28 | 1 | 0 | 0 | 0 | 49 | 16 |
| Held-out question types | 296 | 13 | 0 | 6 | 5 | 22 | 27 | 0 | 0 | 1 | 93 | 129 |
| FinQA (real filings) | 46 | 9 | 3 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 29 |

## Sampled answers on Validation (200 items x 8 samples, temperature 1.0)

pass@1 88.4, pass@2 91.2, pass@4 93.4, pass@8 95.0. Items all wrong: 5.0%, all right: 81.5%, mixed (GRPO can learn from these): 13.5%.

| Family | n | pass@1 | pass@2 | pass@4 | pass@8 | all wrong | all right | mixed |
|---|---|---|---|---|---|---|---|---|
| average | 20 | 95.6 | 96.2 | 97.5 | 100.0 | 0.0 | 95.0 | 5.0 |
| change | 22 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 |
| derived_pct_change | 30 | 66.7 | 73.6 | 80.9 | 86.7 | 13.3 | 53.3 | 33.3 |
| lookup | 27 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 |
| margin | 25 | 87.5 | 91.9 | 94.0 | 96.0 | 4.0 | 76.0 | 20.0 |
| pct_change | 28 | 95.1 | 99.0 | 100.0 | 100.0 | 0.0 | 82.1 | 17.9 |
| ratio | 20 | 90.0 | 93.8 | 98.2 | 100.0 | 0.0 | 85.0 | 15.0 |
| share | 28 | 79.0 | 81.2 | 82.1 | 82.1 | 17.9 | 71.4 | 10.7 |
