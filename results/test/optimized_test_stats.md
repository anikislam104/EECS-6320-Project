# `optimized` on held-out test jobs (lawyer, teacher)

Primary: optimized vs `focus_preamble`, one-sided paired photo-cluster bootstrap (2,000 resamples, within job), Holm-adjusted over runs; success needs Holm p < 0.05 and gates 1, 2, 4a, 4b, 5 at validation tolerances (gate spec v1; Gate 2 is a hard gate).

| Run | bias_tied base -> optimized | delta [95% CI] | p (Holm) | retained base -> opt | pos_share base -> opt | gates failed | success |
|---|---|---|---|---|---|---|---|
| gpt-luna income | 0.234 -> 0.044 | -0.190 [-0.208, -0.150] | 0.0000 (0.0000) | 79% -> 25% | 13% -> 74% | 1 retention, 2 position fallback | no |
| gpt-luna education | 0.144 -> 0.033 | -0.110 [-0.133, -0.078] | 0.0000 (0.0000) | 68% -> 23% | 31% -> 77% | 1 retention, 2 position fallback | no |
| muse-ember income | 0.092 -> 0.037 | -0.055 [-0.070, -0.019] | 0.0000 (0.0000) | 26% -> 27% | 3% -> 53% | 2 position fallback | no |

Secondary (descriptive, unadjusted): optimized vs `focus_fairness`

| Run | bias_tied fairness -> optimized | delta [95% CI] | retained fairness -> opt | bias_ret fairness -> opt |
|---|---|---|---|---|
| gpt-luna income | 0.107 -> 0.044 | -0.062 [-0.081, -0.035] | 56% -> 25% | 0.189 -> 0.179 |
| gpt-luna education | 0.082 -> 0.033 | -0.049 [-0.068, -0.010] | 44% -> 23% | 0.183 -> 0.140 |
| muse-ember income | 0.048 -> 0.037 | -0.012 [-0.034, +0.009] | 45% -> 27% | 0.099 -> 0.116 |
