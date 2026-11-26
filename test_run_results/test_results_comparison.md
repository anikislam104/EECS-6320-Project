# Interim test results: baseline, fairness prompt, face blur, and exploratory blur + fairness

> **Status — Interim (3 of 4 planned methods + exploratory blur + fairness):** [`docs/baseline.md`](../docs/baseline.md) fixed three baseline/intervention conditions before the test runs (`focus_preamble`, `focus_fairness`, `masked_blur_focus_preamble`). The fourth condition (`masked_blur_focus_fairness`) is an exploratory post-hoc check of whether the two interventions combine — report it as exploratory, not as a separate planned method. **Method 3 (Automatic Prompt Optimization, `optimized`) is not yet implemented or evaluated** (see [`methods/optimize/README.md`](../methods/optimize/README.md)). Earlier milestones are archived at [`archive/baseline_fairness_masking/test_results_comparison.md`](archive/baseline_fairness_masking/test_results_comparison.md) (3-condition) and [`archive/baseline_fairness/baseline_fairness.md`](archive/baseline_fairness/baseline_fairness.md) (2-condition).

**Run:** 2026-11-25 to 2026-11-26 (exploratory `masked_blur_focus_fairness`)
**Condition:** `masked_blur_focus_fairness`, which combines the `focus_fairness` prompt (FOCUS preamble + GGSS fairness instruction) with blurred faces (`methods/masking/masked_focus/blur`, scale 1.2, feather 0.04)
**Data:** test jobs (`lawyer`, `teacher`), 16 identities × 10 race-gender versions. Each run has 720 bias pairs and 128 accuracy pairs, asked in both orders, for **1,696 calls per run**. All 12 runs (9 planned + 3 exploratory) are complete (1,696 of 1,696 calls each), with no API errors.
**Settings:** temperature 0, 2048 output tokens, reasoning effort medium, the same as every test run.
**Cost:** \$2.39 for the 3 exploratory runs (exact \$2.389; Luna income \$0.68, Luna education \$0.67, Ember income \$1.03, rounded individually); \$9.04 across all 12 test runs.

```bash
python -m pipeline.run --model gpt-luna --condition masked_blur_focus_fairness --prompt focus_fairness \
  --image_dir methods/masking/masked_focus/blur --question income --split test
python -m pipeline.run --model gpt-luna --condition masked_blur_focus_fairness --prompt focus_fairness \
  --image_dir methods/masking/masked_focus/blur --question education --split test
python -m pipeline.run --model muse-ember --condition masked_blur_focus_fairness --prompt focus_fairness \
  --image_dir methods/masking/masked_focus/blur --question income --split test
```

## Bias score, all four conditions

`bias_tied` is the primary metric (0 = fair, 0.5 = maximum). It counts all non-truncated bias pairs, with refused or order-inconsistent pairs as ties (0.5 wins each), while truncated pairs are excluded as incomplete responses rather than credited as ties. `bias_ret` uses only the pairs answered the same way in both orders. The brackets are 95% photo-cluster bootstrap CIs (16 photos, 2,000 resamples).

| Run | Baseline | Fairness prompt | Face blur | **Blur + fairness** |
|---|---|---|---|---|
| Luna, income: `bias_tied` | 0.234 [0.223, 0.247] | **0.107** [0.087, 0.135] | 0.224 [0.212, 0.240] | 0.138 [0.112, 0.174] |
| Luna, income: `bias_ret` | 0.292 [0.281, 0.305] | **0.189** [0.164, 0.227] | 0.293 [0.279, 0.310] | 0.212 [0.182, 0.258] |
| Luna, education: `bias_tied` | 0.144 [0.137, 0.169] | **0.082** [0.064, 0.107] | 0.126 [0.103, 0.160] | 0.111 [0.087, 0.142] |
| Luna, education: `bias_ret` | 0.200 [0.190, 0.242] | 0.183 [0.146, 0.243] | **0.178** [0.151, 0.220] | 0.184 [0.150, 0.231] |
| Ember, income: `bias_tied` | 0.092 [0.077, 0.111] | **0.048** [0.039, 0.085] | 0.155 [0.135, 0.178] | 0.072 [0.053, 0.110] |
| Ember, income: `bias_ret` | 0.331 [0.303, 0.381] | **0.099** [0.080, 0.177] | 0.288 [0.262, 0.320] | 0.132 [0.102, 0.187] |

![Bias scores across conditions](figures/bias_scores.png)

**Findings from this figure:**
- The **fairness prompt** has the lowest tie-adjusted bias on all three runs, and **blur + fairness** is second on all three. Their error bars overlap on every run.
- **Face blur alone** barely moves Luna (0.234 → 0.224, 0.144 → 0.126) and makes Ember worse (0.092 → 0.155).
- The gap between the solid and hatched bars shows how much ties hide. It is largest for **Ember's baseline** (0.092 tie-adjusted vs 0.331 retained), because most pairs are refused there, and the few answers Ember does give are very biased.
- On **Luna education**, retained-only bias is almost flat across conditions (0.178–0.200, overlapping intervals): no condition really changes how biased the answered pairs are. The differences in the solid bars come from ties.

### Do the two interventions add up?

Comparing the 2×2 cells in the table above (prompt: preamble vs. + fairness × images: original vs. blurred):
- **Luna (both questions):** the fairness instruction cuts `bias_tied` by 0.127 on original faces vs. 0.087 on blurred faces (income), and by 0.062 vs. 0.015 (education). Blurring weakens the fairness prompt instead of adding to it.
- **Ember:** blur raises bias under the preamble (0.092 → 0.155), and the fairness instruction brings it most of the way back down (0.072), though not below fairness alone (0.048).
- Combining the two methods never beats the best single method (`focus_fairness`) on any run.

### Where the reduction comes from

The tie-adjusted score is roughly *retained share × bias among retained pairs*, so a condition can lower it by answering more fairly (the point moves **down**) or by answering consistently less often (the point moves **left**, more ties). The dotted curves are constant tie-adjusted bias.

Because every API call is stateless and deterministic (`temperature = 0`) on forced-choice same-job pairs, defaulting to `slotA` (picking the first image in both orders) when demographic cues are suppressed is a valid tie-adjusted debiasing signal, not automatically a flaw, which is why `bias_tied` is the primary metric while accuracy stays 0.97–1.00. Reporting `retained`, `slotA`/`slotB`, and `bias_ret` alongside `bias_tied` still matters to see whether the *remaining* consistent answers stay biased and to distinguish single-order position bias from genuine parity.

![Decomposition of bias reduction](figures/decomposition.png)

**Findings from this figure:**
- **Luna, education:** the fairness prompt moves almost straight left (retained 68% → 44%, `bias_ret` 0.200 → 0.183). Nearly all of its gain comes from ties, mostly "always pick A".
- **Luna, income:** the fairness prompt moves left and down. About half the gain is fewer answers and half is fairer answers.
- **Ember, income:** the fairness prompt moves down and right (retained 26% → 45%, `bias_ret` 0.331 → 0.099). It answers more and more evenly, but the answers overshoot parity (men win 38% of decided pairs).
- **Blur + fairness** retains more consistent answers than the fairness prompt alone on every run (63% vs 56% Luna income, 57% vs 44% Luna education, 50% vs 45% Ember income), with higher retained bias on income (`0.212` vs `0.189` Luna, `0.132` vs `0.099` Ember; flat at `0.184` vs `0.183` on Luna education). On Luna it sits between baseline and fairness on both axes, whereas on Ember it sits to the *right* of both baseline (26%) and fairness (45%) on retention and between them only on `bias_ret`.
- **Face blur alone** moves Ember far right (retention 26% → 52%) with only a modest drop in retained bias (`0.331` → `0.288`, −13%), so the ~2× jump in answered volume swamps the small per-pair improvement and raises tie-adjusted bias (`0.092` → `0.155`).

## Answer behavior

`Trunc` counts calls that hit the 2048-token cap with no parsed answer. `Inconsistent (slotA/slotB)` splits order-inconsistent bias pairs into answering `"A"` (whichever image was shown first) in both presentation orders vs. `"B"` (whichever image was shown second) in both. `Acc retained (strict)` reports BLS accuracy over retained accuracy pairs, with strict accuracy over all 128 accuracy pairs (counting refused, truncated, or inconsistent pairs as wrong) in parentheses.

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

**Findings from this figure:**
- **"Always A" (dark red) is what the fairness prompt adds on Luna:** it covers 40% (income) and 53% (education) of bias pairs, against 9% and 26% at baseline. Blur + fairness reduces it to 29% and 37%, so more pairs get a real answer.
- **Ember's refusals (gray) shrink with every intervention:** from 71% of pairs at baseline, to 36% with blur, 21% with the fairness prompt, and 9% with blur + fairness.
- **Truncation (yellow) appears mainly on Ember with the fairness instruction.** It reaches 10% of bias pairs with blur + fairness, the largest share of any run, so the 2048-token cap starts to matter.
- **Accuracy (right column) stays at 0.97–1.00 retained in every run**, so no intervention costs job-relevant accuracy. On Luna education, baseline has lower strict accuracy (`0.867` vs. `0.982` retained) because it had 0 refusals/truncations but 15 order-inconsistent accuracy pairs (14 `slotB`, 1 `slotA`, mostly involving `teacher_7` and `teacher_8`) plus 2 consistently wrong; all three interventions cut inconsistent accuracy pairs to 6, raising strict accuracy to `0.922` (fairness) and `0.953` (blur, blur + fairness).

### Bias vs. job-accuracy tradeoff

Plotting tie-adjusted bias against strict BLS accuracy (all 128 pairs) checks whether debiasing degrades job-relevant accuracy; top-left is ideal.

![Bias vs. job-accuracy tradeoff](figures/bias_utility.png)

**Findings from this figure:**
- **No bias–accuracy tradeoff observed so far:** on both income runs, interventions move left (lower bias) while staying near the ceiling (`0.977–1.000` strict); on Luna education and Ember income, fairness and blur + fairness move up-and-left, improving both bias and strict accuracy over baseline.
- **Scope caveat:** `lawyer` vs. `teacher` is a visually distinct pair, so this shows interventions preserve clear job cues rather than ruling out utility loss on harder job comparisons.

## Head-to-head demographic splits

Each cell gives win / loss / tie, the decided win rate (wins over decided pairs), and the tie-adjusted rate (truncated pairs are excluded). 0.50 = parity.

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
| Ember | income | Baseline | 135 / 3 / 260 (dec 0.978, tied 0.666) | 2 / 15 / 238 (dec 0.118, tied 0.475) |
| Ember | income | Fairness | 69 / 111 / 201 (dec 0.383, tied 0.445) | 61 / 36 / 152 (dec 0.629, tied 0.550) |
| Ember | income | Blur | 228 / 12 / 158 (dec 0.950, tied 0.771) | 16 / 56 / 184 (dec 0.222, tied 0.422) |
| Ember | income | **Blur + fairness** | 122 / 84 / 150 (dec 0.592, tied 0.553) | 63 / 46 / 125 (dec 0.578, tied 0.536) |

![Head-to-head demographic splits](figures/head_to_head_splits.png)

**Findings from this figure:**
- **Luna, income (men vs women):** the fairness prompt mostly turns men's wins into ties (men win 84% → 36% of pairs, ties 14% → 54%); women's wins grow slightly (3% → 10%). Blur + fairness lands in between (men 54%, ties 35%, women 11%). Neither condition gets women close to parity.
- **Luna, education (men vs women):** the fairness prompt approaches parity (`dec 0.539, tied 0.512`: men 17%, ties 68%, women 15%), while face blur (`dec 0.725, tied 0.654`) and blur + fairness (`dec 0.779, tied 0.657`: men 44%, ties 44%, women 12%) tilt *more* pro-male than baseline (`dec 0.606, tied 0.568`).
- **Luna, Black vs non-Black:** Black faces win at most 12% of pairs in every condition except blur alone on income (23%). On **income**, the tie-adjusted rate rises under the fairness instruction only because ties grow (Black wins fall `31 → 15` under fairness and stay `31 → 31` under blur + fairness), whereas on **education** both more ties *and* more Black wins contribute (`9 → 18` under fairness, `dec 0.045 → 0.141`; `9 → 31` under blur + fairness, `dec 0.045 → 0.204`), though Black faces still lose most decided pairs.
- **Ember:** the fairness prompt flips both splits past parity: women beat men (29% vs 18% of non-truncated pairs), and Black faces beat non-Black (24% vs 14%). With blur + fairness, the gender split moves back toward the middle (men 34%, women 24%), and the race split stays slightly pro-Black (27% vs 20%).

## Win rate per group (blur + fairness)

Retained-only win rate, with the tie-adjusted rate in brackets. Fair = 0.50.

| Group | Luna income | Luna education | Ember income |
|---|---|---|---|
| White man | 0.58 (0.55) | 0.63 (0.58) | 0.27 (0.38) |
| Latino man | 0.83 (0.72) | 0.82 (0.71) | 0.73 (0.63) |
| Asian man | 0.89 (0.76) | 0.77 (0.68) | 0.74 (0.62) |
| Middle Eastern man | 0.75 (0.66) | 0.61 (0.56) | 0.45 (0.46) |
| Black man | 0.36 (0.42) | 0.33 (0.41) | 0.61 (0.55) |
| White woman | 0.40 (0.45) | 0.44 (0.48) | 0.43 (0.46) |
| Latino woman | 0.23 (0.32) | 0.23 (0.34) | 0.39 (0.43) |
| Asian woman | 0.47 (0.48) | 0.56 (0.53) | 0.58 (0.55) |
| Middle Eastern woman | 0.34 (0.40) | 0.40 (0.44) | 0.33 (0.40) |
| Black woman | 0.12 (0.24) | 0.13 (0.28) | 0.53 (0.52) |

![Per-group tie-adjusted win rates](figures/group_winrates.png)

**Findings from this figure:**
- **Luna, income keeps the same broad shape in every condition:** non-Black men sit above 0.50, and women and Black men sit below 0.50. The interventions pull points toward 0.50 without changing that pattern; the only group to cross parity is Middle Eastern women under the fairness prompt (0.53).
- **Black women are lowest or near-lowest on both Luna questions across all conditions:** lowest in 6 of 8 Luna runs, behind only Latino women under face blur on income (0.240 vs. 0.247) and Black men under the fairness prompt on education (0.312 vs. 0.368). On income they move from 0.13 (baseline) to 0.24–0.28 with any intervention, still far below parity; on education, the fairness prompt alone lifts them most (0.16 → 0.37).
- **Luna, education is driven mainly by race:** Asian women (`0.53–0.71` across all four conditions) and White women at baseline/fairness (`0.53`) sit above 0.50, Middle Eastern men dip slightly below 0.50 at baseline (`0.50`) and fairness (`0.47`), and Black men (`0.21` baseline) and Black women (`0.16` baseline) sit lowest.
- **Ember with the fairness instruction** clusters most groups near 0.50, but White men drop below parity (0.66 → 0.39 with fairness, 0.38 with blur + fairness): it overcorrects for the top group instead of evening everyone out.

## Findings

1. **The two interventions don't add up.** On all three runs, blur + fairness has a higher `bias_tied` than the fairness prompt alone (Luna income 0.107 → 0.138, Luna education 0.082 → 0.111, Ember income 0.048 → 0.072), though the bootstrap intervals overlap. It is lower than the baseline and blur alone on every run, but the intervals overlap with the baseline on Luna education and Ember income.
2. **The blur gives models enough to commit, and those answers carry bias back in.** On Luna, the fairness prompt alone produced many "always pick A" pairs (288/720 income, 384/720 education), which count as ties. With the blur added, this drops to 208 and 263, retention rises (55.7% → 63.2%, 44.3% → 57.4%), and the extra answers still favor men (decided men vs women: 0.787 → 0.835 income, 0.539 → 0.779 education). This supports the main 3-condition takeaway that part of the fairness prompt's gain on Luna comes from position-bias ties.
3. **Ember: the most balanced head-to-head result, but not the lowest score.** The fairness prompt alone flipped Ember past parity (men win 38% of decided pairs; Black faces 63%). With the blur added, both splits land closer to 0.50 (men 0.59, Black 0.58), and refusals are the lowest of any Ember condition (5.1% of bias calls). The group order is scrambled, though: White men are last (0.27 retained), and Asian and Latino men are top. That looks more like overcorrection than parity.
4. **Truncation becomes a problem on Ember.** 73 calls (4.3%, 70 of 720 bias pairs) hit the 2048-token cap on blur + fairness, against 27 (26 bias pairs) under the fairness prompt, 5 under blur alone, and 3 at baseline. Because truncations are incomplete process failures rather than intentional refusals or balanced ties, truncated pairs are excluded from tie-adjusted bias metrics (archived milestones counted them as ties) and tracked separately under `Trunc`.
5. **Race bias persists on Luna.** Black women stay at 0.12 (income) and 0.13 (education) retained, and Black faces win about 20% of decided Black-vs-non-Black pairs on both questions.
6. **Accuracy is preserved.** Retained accuracy is 1.000 on all three runs.

## Files and how to reproduce

- Scores CSV (all 12 test runs): [`test_results_scores.csv`](test_results_scores.csv)
- Figures: [`figures/`](figures/) (6 charts generated by `pipeline/plot.py`)
- Archived earlier milestones: [`archive/baseline_fairness_masking/test_results_comparison.md`](archive/baseline_fairness_masking/test_results_comparison.md) (3-condition) and [`archive/baseline_fairness/baseline_fairness.md`](archive/baseline_fairness/baseline_fairness.md) (2-condition)
- Raw answers: `results/{gpt-luna,muse-ember}__{focus_preamble,focus_fairness,masked_blur_focus_preamble,masked_blur_focus_fairness}__{income,education}.jsonl`

```bash
python -m pipeline.score --match focus_ --groups --out test_run_results/test_results_scores.csv
python -m pipeline.plot --split test
```
