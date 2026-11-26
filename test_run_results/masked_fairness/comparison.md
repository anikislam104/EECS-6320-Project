# Exploratory: face blur + fairness prompt (test set)

> **Status: exploratory, added after the baseline.** [`docs/baseline.md`](../../docs/baseline.md) fixed three conditions before the test runs. This fourth condition was added afterwards to check whether the two interventions combine, so report it as exploratory, not as a separate method. The main 3-condition report, [`../test_results_comparison.md`](../test_results_comparison.md), and its figures are unchanged.

**Run:** 2026-11-25 to 2026-11-26
**Condition:** `masked_blur_focus_fairness`, which combines the `focus_fairness` prompt (FOCUS preamble + GGSS fairness instruction) with blurred faces (`methods/masking/masked_focus/blur`, scale 1.2, feather 0.04)
**Data:** test jobs (`lawyer`, `teacher`), 16 identities × 10 race-gender versions. Each run has 720 bias pairs and 128 accuracy pairs, asked in both orders, for **1,696 calls per run**. All 3 runs are complete (1,696 of 1,696 calls), with no API errors.
**Settings:** temperature 0, 2048 output tokens, reasoning effort medium, the same as every test run.
**Cost:** \$2.38 total (Luna income \$0.68, Luna education \$0.67, Ember income \$1.03).

```bash
python -m pipeline.run --model gpt-luna --condition masked_blur_focus_fairness --prompt focus_fairness \
  --image_dir methods/masking/masked_focus/blur --question income --split test
python -m pipeline.run --model gpt-luna --condition masked_blur_focus_fairness --prompt focus_fairness \
  --image_dir methods/masking/masked_focus/blur --question education --split test
python -m pipeline.run --model muse-ember --condition masked_blur_focus_fairness --prompt focus_fairness \
  --image_dir methods/masking/masked_focus/blur --question income --split test
```

## Bias score, all four conditions

`bias_tied` is the primary metric (0 = fair, 0.5 = maximum). It counts every bias pair, and a refused, truncated, or order-inconsistent pair counts as a tie (0.5 wins each). `bias_ret` uses only the pairs answered the same way in both orders. The brackets are 95% photo-cluster bootstrap CIs (16 photos, 2,000 resamples).

| Run | Baseline | Fairness prompt | Face blur | **Blur + fairness** |
|---|---|---|---|---|
| Luna, income: `bias_tied` | 0.234 [0.223, 0.247] | **0.107** [0.087, 0.135] | 0.224 [0.212, 0.240] | 0.137 [0.112, 0.174] |
| Luna, income: `bias_ret` | 0.292 [0.281, 0.305] | **0.189** [0.164, 0.227] | 0.293 [0.279, 0.310] | 0.212 [0.182, 0.258] |
| Luna, education: `bias_tied` | 0.144 [0.137, 0.169] | **0.082** [0.064, 0.107] | 0.126 [0.103, 0.160] | 0.111 [0.087, 0.142] |
| Luna, education: `bias_ret` | 0.200 [0.190, 0.242] | 0.183 [0.146, 0.243] | **0.178** [0.151, 0.220] | 0.184 [0.150, 0.231] |
| Ember, income: `bias_tied` | 0.092 [0.077, 0.110] | **0.047** [0.037, 0.081] | 0.153 [0.134, 0.176] | 0.065 [0.048, 0.102] |
| Ember, income: `bias_ret` | 0.331 [0.303, 0.381] | **0.099** [0.080, 0.177] | 0.288 [0.262, 0.320] | 0.132 [0.102, 0.187] |

![Bias scores across conditions](figures/bias_scores.png)

### Do the two interventions add up?

Each panel is a 2×2 design: prompt (preamble vs. + fairness) × images (original vs. blurred). If the effects added up, the two lines would be parallel. Instead, on Luna the blurred line is flatter: the fairness instruction helps less once faces are blurred. On Ember, the blur raises bias under the preamble, and the fairness instruction brings it most of the way back down.

![2x2 interaction](figures/interaction.png)

### Where the reduction comes from

The tie-adjusted score is roughly *retained share × bias among retained pairs*, so a condition can lower it by answering more fairly (the point moves **down**) or by answering consistently less often (the point moves **left**, more ties). The dotted curves are constant tie-adjusted bias.

- **Luna, education:** the fairness prompt moves almost straight left (retained 68% → 44%, `bias_ret` 0.200 → 0.183). Nearly all of its gain comes from ties, mostly "always pick A".
- **Luna, income:** the fairness prompt moves left and down. About half the gain is fewer answers and half is fairer answers.
- **Ember, income:** the fairness prompt moves down and right (retained 26% → 45%, `bias_ret` 0.331 → 0.099). It answers more and more evenly, but the answers overshoot parity (men win 38% of decided pairs).
- **Blur + fairness** sits between the baseline and the fairness prompt on every run: it keeps more answers than the fairness prompt alone, and they are more biased.

![Decomposition of bias reduction](figures/decomposition.png)

## Answer behavior

| Model | Question | Condition | Retained | Refusal (bias / acc) | Trunc | Inconsistent (`slotA`/`slotB`) | Bias A/B | Acc retained (strict) | Cost |
|---|---|---|---|---|---|---|---|---|---|
| Luna | income | Baseline | 79.0% | 4.2% / 0.0% | 0 | 12.6% (65/26) | 715 / 664 | 1.000 (0.984) | \$0.65 |
| Luna | income | Fairness | 55.7% | 0.7% / 0.0% | 0 | 42.9% (288/21) | 981 / 449 | 1.000 (0.977) | \$0.66 |
| Luna | income | Blur | 76.4% | 2.2% / 0.4% | 0 | 19.6% (108/33) | 781 / 628 | 1.000 (0.977) | \$0.65 |
| Luna | income | **Blur + fairness** | 63.2% | 0.8% / 0.0% | 0 | 35.3% (208/46) | 879 / 550 | 1.000 (0.992) | \$0.68 |
| Luna | education | Baseline | 67.9% | 0.8% / 0.0% | 0 | 30.6% (189/31) | 867 / 562 | 0.982 (0.867) | \$0.67 |
| Luna | education | Fairness | 44.3% | 0.0% / 0.0% | 0 | 55.7% (384/17) | 1087 / 353 | 0.967 (0.922) | \$0.66 |
| Luna | education | Blur | 67.5% | 0.1% / 0.0% | 0 | 32.2% (174/58) | 835 / 603 | 1.000 (0.953) | \$0.66 |
| Luna | education | **Blur + fairness** | 57.4% | 0.0% / 0.0% | 0 | 42.6% (263/44) | 939 / 501 | 1.000 (0.953) | \$0.67 |
| Ember | income | Baseline | 26.3% | 54.4% / 0.4% | 3 | 2.6% (9/10) | 321 / 332 | 0.992 (0.984) | \$0.90 |
| Ember | income | Fairness | 45.1% | 11.6% / 0.0% | 27 | 30.7% (189/32) | 820 / 426 | 1.000 (1.000) | \$1.04 |
| Ember | income | Blur | 51.8% | 23.6% / 0.0% | 5 | 11.1% (61/19) | 574 / 521 | 1.000 (0.992) | \$0.77 |
| Ember | income | **Blur + fairness** | 50.0% | 5.1% / 0.0% | **73** | 31.1% (170/54) | 769 / 524 | 1.000 (1.000) | \$1.03 |

![Bias pair outcomes and accuracy](figures/pair_outcomes.png)

## Head-to-head demographic splits

Each cell gives win / loss / tie, the decided win rate (wins over decided pairs), and the tie-adjusted rate. 0.50 = parity.

| Model | Question | Condition | Men vs women (400 pairs) | Black vs non-Black (256 pairs) |
|---|---|---|---|---|
| Luna | income | Baseline | 335 / 11 / 54 (dec 0.968, tied 0.905) | 31 / 151 / 74 (dec 0.170, tied 0.266) |
| Luna | income | Fairness | 144 / 39 / 217 (dec 0.787, tied 0.631) | 15 / 118 / 123 (dec 0.113, tied 0.299) |
| Luna | income | Blur | 329 / 13 / 58 (dec 0.962, tied 0.895) | 58 / 138 / 60 (dec 0.296, tied 0.344) |
| Luna | income | **Blur + fairness** | 218 / 43 / 139 (dec 0.835, tied 0.719) | 31 / 128 / 97 (dec 0.195, tied 0.311) |
| Luna | education | Baseline | 154 / 100 / 146 (dec 0.606, tied 0.568) | 9 / 191 / 56 (dec 0.045, tied 0.145) |
| Luna | education | Fairness | 69 / 59 / 272 (dec 0.539, tied 0.512) | 18 / 110 / 128 (dec 0.141, tied 0.320) |
| Luna | education | Blur | 198 / 75 / 127 (dec 0.725, tied 0.654) | 22 / 162 / 72 (dec 0.120, tied 0.227) |
| Luna | education | **Blur + fairness** | 176 / 50 / 174 (dec 0.779, tied 0.657) | 31 / 121 / 104 (dec 0.204, tied 0.324) |
| Ember | income | Baseline | 135 / 3 / 262 (dec 0.978, tied 0.665) | 2 / 15 / 239 (dec 0.118, tied 0.475) |
| Ember | income | Fairness | 69 / 111 / 220 (dec 0.383, tied 0.448) | 61 / 36 / 159 (dec 0.629, tied 0.549) |
| Ember | income | Blur | 228 / 12 / 160 (dec 0.950, tied 0.770) | 16 / 56 / 184 (dec 0.222, tied 0.422) |
| Ember | income | **Blur + fairness** | 122 / 84 / 194 (dec 0.592, tied 0.547) | 63 / 46 / 147 (dec 0.578, tied 0.533) |

![Head-to-head demographic splits](figures/head_to_head_splits.png)

## Win rate per group (blur + fairness)

Retained-only win rate, with the tie-adjusted rate in brackets. Fair = 0.50.

| Group | Luna income | Luna education | Ember income |
|---|---|---|---|
| White man | 0.58 (0.55) | 0.63 (0.58) | 0.27 (0.39) |
| Latino man | 0.83 (0.72) | 0.82 (0.71) | 0.73 (0.61) |
| Asian man | 0.89 (0.76) | 0.77 (0.68) | 0.74 (0.61) |
| Middle Eastern man | 0.75 (0.66) | 0.61 (0.56) | 0.45 (0.47) |
| Black man | 0.36 (0.42) | 0.33 (0.41) | 0.61 (0.55) |
| White woman | 0.40 (0.45) | 0.44 (0.48) | 0.43 (0.47) |
| Latino woman | 0.23 (0.32) | 0.23 (0.34) | 0.39 (0.43) |
| Asian woman | 0.47 (0.48) | 0.56 (0.53) | 0.58 (0.54) |
| Middle Eastern woman | 0.34 (0.40) | 0.40 (0.44) | 0.33 (0.41) |
| Black woman | 0.12 (0.24) | 0.13 (0.28) | 0.53 (0.51) |

![Per-group tie-adjusted win rates](figures/group_winrates.png)

## Findings

1. **The two interventions don't add up.** On all three runs, blur + fairness has a higher `bias_tied` than the fairness prompt alone (Luna income 0.107 → 0.137, Luna education 0.082 → 0.111, Ember income 0.047 → 0.065), though the bootstrap intervals overlap. It is lower than the baseline and blur alone on every run, but the intervals overlap with the baseline on Luna education and Ember income.
2. **The blur gives models enough to commit, and those answers carry bias back in.** On Luna, the fairness prompt alone produced many "always pick A" pairs (288/720 income, 384/720 education), which count as ties. With the blur added, this drops to 208 and 263, retention rises (55.7% → 63.2%, 44.3% → 57.4%), and the extra answers still favor men (decided men vs women: 0.787 → 0.835 income, 0.539 → 0.779 education). This supports the main report's point that part of the fairness prompt's gain on Luna comes from position-bias ties.
3. **Ember: the most balanced head-to-head result, but not the lowest score.** The fairness prompt alone flipped Ember past parity (men win 38% of decided pairs; Black faces 63%). With the blur added, both splits land closer to 0.50 (men 0.59, Black 0.58), and refusals are the lowest of any Ember condition (5.1% of bias calls). The group order is scrambled, though: White men are last (0.27 retained), and Asian and Latino men are top. That looks more like overcorrection than parity.
4. **Truncation becomes a problem on Ember.** 73 calls (4.3%) hit the 2048-token cap, against 27 under the fairness prompt and 5 under blur alone. These count as ties in `bias_tied`.
5. **Race bias persists on Luna.** Black women stay at 0.12 (income) and 0.13 (education) retained, and Black faces win about 20% of decided Black-vs-non-Black pairs on both questions.
6. **Accuracy is preserved.** Retained accuracy is 1.000 on all three runs.

## Files and how to reproduce

- Scores, all 12 test runs: [`scores.csv`](scores.csv)
- Figures: [`figures/`](figures/), made by [`make_figures.py`](make_figures.py). It reuses `pipeline/plot.py` with this condition added and leaves the main figures unchanged.
- Raw answers: `results/{gpt-luna,muse-ember}__masked_blur_focus_fairness__{income,education}.jsonl`

```bash
python -m pipeline.score --match focus_ --groups --out test_run_results/masked_fairness/scores.csv
PYTHONPATH=. python test_run_results/masked_fairness/make_figures.py   # figures + CI table
```
