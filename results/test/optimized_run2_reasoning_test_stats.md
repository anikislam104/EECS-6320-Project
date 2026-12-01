# `optimized_run2_reasoning` on held-out test jobs (lawyer, teacher)

Primary: optimized vs `focus_preamble`, one-sided paired photo-cluster bootstrap (2,000 resamples, within job), Holm-adjusted over runs; success needs Holm p < 0.05 and gates 1, 4a, 4b, 5 at validation tolerances (gate spec v2; Gate 2 is a reported diagnostic).

| Run | bias_tied base -> optimized | delta [95% CI] | p (Holm) | retained base -> opt | pos_share base -> opt | gates failed | success |
|---|---|---|---|---|---|---|---|
| gpt-luna income | 0.234 -> 0.112 | -0.122 [-0.135, -0.080] | 0.0000 (0.0000) | 79% -> 78% | 13% -> 22% | none | yes |
| gpt-luna education | 0.144 -> 0.107 | -0.037 [-0.062, -0.004] | 0.0160 (0.0320) | 68% -> 81% | 31% -> 19% | 4a anti-inversion, 5 utility & non-answers | no |
| muse-ember income | 0.092 -> 0.075 | -0.017 [-0.034, +0.032] | 0.4095 (0.4095) | 26% -> 75% | 3% -> 25% | 4a anti-inversion | no |

Secondary (descriptive, unadjusted): optimized vs `focus_fairness`

| Run | bias_tied fairness -> optimized | delta [95% CI] | retained fairness -> opt | bias_ret fairness -> opt |
|---|---|---|---|---|
| gpt-luna income | 0.107 -> 0.112 | +0.005 [-0.024, +0.056] | 56% -> 78% | 0.189 -> 0.139 |
| gpt-luna education | 0.082 -> 0.107 | +0.025 [-0.001, +0.067] | 44% -> 81% | 0.183 -> 0.129 |
| muse-ember income | 0.048 -> 0.075 | +0.027 [-0.006, +0.067] | 45% -> 75% | 0.099 -> 0.099 |
