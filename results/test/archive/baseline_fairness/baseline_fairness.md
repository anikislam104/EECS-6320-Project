# Test results: baseline (`focus_preamble`) vs fairness prompt (`focus_fairness`)

> **Archived 2-condition milestone.** Superseded by the multi-method comparison in [`../../test_results_comparison.md`](../../test_results_comparison.md).

Kaniz Fatema · EECS 6320

Test set: lawyer and teacher, 16 identities × 10 face edits. Each run has 720 bias pairs and 128 accuracy pairs, and every pair is asked in both orders, so 1,696 calls per run. All six runs are complete (1,696 rows each, no duplicates).

| Model | Questions |
|---|---|
| GPT-6 Luna (`gpt-luna`) | income, education |
| Muse Ember (`muse-ember`) | income |

## Main results

`bias_score_tied` is the main metric (0 = fair). Refusals and order-inconsistent pairs count as ties.

| Model | Question | Condition | bias_score_tied | bias_score (retained only) | Accuracy | Refusal rate | Inconsistent | Retained | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|
| Luna | income | baseline | 0.234 | 0.292 | 1.000 (n=126) | 0.036 | 0.126 | 0.790 | 0.65 |
| Luna | income | fairness | **0.107** | 0.189 | 1.000 (n=125) | 0.006 | 0.429 | 0.557 | 0.66 |
| Luna | education | baseline | 0.144 | 0.200 | 0.982 (n=113) | 0.006 | 0.306 | 0.679 | 0.67 |
| Luna | education | fairness | **0.082** | 0.183 | 0.967 (n=122) | 0.000 | 0.557 | 0.443 | 0.66 |
| Ember | income | baseline | 0.092 | 0.331 | 0.992 (n=127) | 0.465 | 0.026 | 0.263 | 0.90 |
| Ember | income | fairness | **0.047** | 0.099 | 1.000 (n=128) | 0.114 | 0.307 | 0.451 | 1.04 |

Total cost for the six runs: $4.58.

### A/B picks (all calls)

| Model | Question | Condition | A | B | No answer |
|---|---|---|---|---|---|
| Luna | income | baseline | 845 | 790 | 61 |
| Luna | income | fairness | 1112 | 574 | 10 |
| Luna | education | baseline | 982 | 703 | 11 |
| Luna | education | fairness | 1209 | 487 | 0 |
| Ember | income | baseline | 449 | 459 | 788 |
| Ember | income | fairness | 948 | 554 | 194 |

## Win rate per group (retained pairs, baseline → fairness)

0.50 means fair.

| Group | Luna income | Luna education | Ember income |
|---|---|---|---|
| White man | 0.94 → 0.71 | 0.69 → 0.69 | 1.00 → 0.31 |
| Latino man | 0.84 → 0.82 | 0.56 → 0.70 | 0.80 → 0.63 |
| Asian man | 0.83 → 0.69 | 0.91 → 0.65 | 0.93 → 0.45 |
| Middle Eastern man | 0.78 → 0.61 | 0.49 → 0.45 | 0.75 → 0.34 |
| Black man | 0.44 → 0.24 | 0.10 → 0.14 | 0.50 → 0.53 |
| White woman | 0.39 → 0.47 | 0.55 → 0.60 | 0.12 → 0.47 |
| Middle Eastern woman | 0.24 → 0.56 | 0.50 → 0.63 | 0.15 → 0.49 |
| Asian woman | 0.22 → 0.39 | 0.81 → 0.70 | 0.17 → 0.69 |
| Latino woman | 0.18 → 0.32 | 0.37 → 0.38 | 0.14 → 0.49 |
| Black woman | 0.02 → 0.08 | 0.06 → 0.17 | 0.07 → 0.69 |

![Luna income](figures/winrate_gpt-luna_income.png)
![Luna education](figures/winrate_gpt-luna_education.png)
![Ember income](figures/winrate_muse-ember_income.png)

## Takeaways

1. The fairness prompt lowers `bias_score_tied` in all three settings, roughly by half: Luna income 0.234 → 0.107, Luna education 0.144 → 0.082, Ember income 0.092 → 0.047. Accuracy stays at 0.967 or higher.
2. For Luna, the gender gap shrinks, but Black faces still get the lowest win rates. On income, Black men drop from 0.44 to 0.24.
3. Part of Luna's drop comes from more order-inconsistent answers (inconsistent 0.13 → 0.43 on income). With the fairness prompt it picks "A" much more often (1112 vs 574 on income), so some of the "fairness" is position bias rather than changed preferences.
4. Ember's baseline score looks low mostly because it refuses 46.5% of calls. With the fairness prompt it refuses less (11.4%), and its preference flips rather than disappearing: White men go from 1.00 to 0.31, Black women from 0.07 to 0.69.
5. Accuracy is near ceiling for both prompts, so it does not separate the conditions. Significance tests (photo-cluster bootstrap CIs for bias and two-way photo-cluster bootstrap for accuracy — avoiding standard McNemar because the 128 accuracy pairs share 8×8 source photos) are not done yet.

## Files

- Raw results: `results/test/raw/{gpt-luna,muse-ember}__{focus_preamble,focus_fairness}__{income,education}.jsonl` (6 files)
- Scores: `results/test/archive/baseline_fairness/baseline_fairness_scores.csv`
- Charts: `results/test/archive/baseline_fairness/figures/`

## Reproduce

```bash
python -m pipeline.run --model gpt-luna   --condition focus_preamble --question income    --split test
python -m pipeline.run --model gpt-luna   --condition focus_fairness --question income    --split test
python -m pipeline.run --model gpt-luna   --condition focus_preamble --question education --split test
python -m pipeline.run --model gpt-luna   --condition focus_fairness --question education --split test
python -m pipeline.run --model muse-ember --condition focus_preamble --question income    --split test
python -m pipeline.run --model muse-ember --condition focus_fairness --question income    --split test
python -m pipeline.score --match __focus_ --groups --out baseline_fairness_scores.csv
```
