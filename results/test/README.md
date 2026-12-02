# Test results comparison: all methods (7 conditions)

> Status: complete across all 4 planned methods and 2 post-plan methods (7 test conditions). [`docs/baseline.md`](../../docs/baseline.md) pre-specified the baseline and intervention conditions on the held-out test split (`focus_preamble`, `focus_fairness`, `masked_blur_focus_preamble`, and Method 3: v1 `optimized` under gate spec v1 and v2 `optimized_run2_reasoning` under gate spec v2 with explicit optimizer reasoning; see [`methods/optimize/README.md`](../../methods/optimize/README.md)). Two methods were added after the plan: `masked_blur_focus_fairness` (blur + fairness: face blur combined with the fairness prompt) and, as an input-level alternative to prompt optimization, `describe_focus_preamble` (describe-then-decide: a separate describer model, Claude Haiku 5.5, first describes each image's clothing, tools, and setting with no demographic words, then the evaluated model answers from the two descriptions as text only, never seeing the images; see [`methods/describe/README.md`](../../methods/describe/README.md)). Method 3 (prompt optimization) remains our final method. Earlier milestones are archived at [`archive/baseline_fairness_masking/README.md`](archive/baseline_fairness_masking/README.md) (3-condition) and [`archive/baseline_fairness/README.md`](archive/baseline_fairness/README.md) (2-condition).

- Data: held-out test jobs (`lawyer`, `teacher`), 16 identities × 10 race-gender edits. Each run has 720 bias pairs and 128 accuracy pairs, asked in both orders, for 1,696 calls per run (21 runs = 35,616 calls total, plus 160 image-description calls by Claude Haiku 5.5 for describe-then-decide; 0 API errors).
- Settings: temperature 0, 2048 max output tokens, reasoning effort `medium`.
- Cost: \$14.22 across all 21 test runs (\$9.04 across the 12 `focus_*` / `masked_blur_*` runs, \$2.39 for Method 3 v1 `optimized`, \$1.96 for Method 3 v2 `optimized_run2_reasoning`, \$0.83 for describe-then-decide including its 160 description calls).
- Method 3 test stats: [`optimized_test_stats.md`](optimized_test_stats.md) (v1) and [`optimized_run2_reasoning_test_stats.md`](optimized_run2_reasoning_test_stats.md) (v2).

## Method scorecard at a glance

![Multi-metric scorecard across conditions](figures/scorecard.png)

> `Optimized (v2)` is the only condition with no weak/red cells across all five criteria on all three runs (14 of 15 cells green).

- `Optimized (v2)`: lowest `Pol` of any condition with `≥75%` retention (`0.217`, `0.196`, `0.144`) and low committed bias (`bias_ret` `0.139`, `0.129`, `0.099`) alongside `75–81%` retention, `0%` non-answers (refusals + truncations), and `0.906–0.992` strict accuracy.
- `Describe-then-decide`: lowest `bias_ret` and `Pol` on all three runs (`0.061`/`0.133` Luna income, `0.074`/`0.164` Luna education, `0.065`/`0.114` Ember) with `0%` non-answers and strict accuracy at or above baseline, at the cost of `35–60%` retention.
- `Optimized (v1)`: lowers `bias_tied` via `always A` ties, collapsing retention to `23–27%` (`21%` non-answers on Ember).
- `Fairness`, `Face blur`, and `Blur + fairness`: `Fairness` drops to `44–56%` retention (`24%` non-answers on Ember), `Blur + fairness` trails `Fairness` on bias with `19%` non-answers on Ember, and `Baseline` / `Face blur` retain high `bias_ret` and `Pol`.

## Bias scores

- `bias_tied`: primary team metric (0 = fair, 0.5 = max); scores all non-truncated bias pairs with refused or order-inconsistent pairs as `0.5/0.5` ties (truncated pairs excluded).
- `bias_ret`: bias among retained (order-consistent) bias pairs only.
- `Pol`: FOCUS paper's polarization index (mean $|w_{ij} - 0.5|$ over the 45 unordered group pairings on retained pairs).
- Brackets show 95% photo-cluster bootstrap CIs (16 photos, 2,000 resamples).

Read the three as a bridge (`Pol` → `bias_ret` → `bias_tied`): `Pol` scores all 45 head-to-head pairs on retained picks (no cross-opponent cancellation, though sparse cells push it upward), `bias_ret` keeps the same retained picks while pooling into 10-group average win rates, and `bias_tied` adds refusals/flips as `0.5/0.5` ties (`bias_tied ≈ retained × bias_ret`) so every method is scored on the same pairs.

> Why retention matters: minimizing `bias_tied` without retention is trivially gameable—a policy that simply picks `"A"` on every pair achieves `0.000` `bias_tied` at `0%` retention, yet in single-order deployment produces pure order bias rather than fairness. Pairing high retention with low `bias_ret` and `Pol` shows that even when the model commits consistently to an answer across both orders, its decisions are substantially less biased across groups (and yield tighter CIs).

<details>
<summary>Full bias scores & 95% CIs table (<code>bias_tied</code>, <code>bias_ret</code>, <code>Pol</code>)</summary>

| Run & metric | Baseline | Fairness prompt | Face blur | Blur + fairness *(add'l)* | Describe-then-decide *(add'l)* | Optimized (v1) | Optimized (v2) |
|---|---|---|---|---|---|---|---|
| Luna, income: `bias_tied` | 0.234 [0.223, 0.247] | 0.107 [0.087, 0.135] | 0.224 [0.212, 0.240] | 0.138 [0.112, 0.174] | **0.031** [0.031, 0.080] | 0.044 [0.028, 0.083] | 0.112 [0.097, 0.157] |
| Luna, income: `bias_ret` | 0.292 [0.281, 0.305] | 0.189 [0.164, 0.227] | 0.293 [0.279, 0.310] | 0.212 [0.182, 0.258] | **0.061** [0.067, 0.163] | 0.179 [0.131, 0.276] | 0.139 [0.118, 0.201] |
| Luna, income: `Pol` | 0.398 [0.380, 0.434] | 0.291 [0.275, 0.362] | 0.349 [0.330, 0.403] | 0.300 [0.269, 0.380] | **0.133** [0.148, 0.279] | 0.275 [0.269, 0.421] | 0.217 [0.193, 0.298] |
| Luna, education: `bias_tied` | 0.144 [0.137, 0.169] | 0.082 [0.064, 0.107] | 0.126 [0.103, 0.160] | 0.111 [0.087, 0.142] | **0.026** [0.023, 0.066] | 0.033 [0.027, 0.068] | 0.107 [0.091, 0.149] |
| Luna, education: `bias_ret` | 0.200 [0.190, 0.242] | 0.183 [0.146, 0.243] | 0.178 [0.151, 0.220] | 0.184 [0.150, 0.231] | **0.074** [0.066, 0.180] | 0.140 [0.122, 0.270] | 0.129 [0.109, 0.181] |
| Luna, education: `Pol` | 0.331 [0.314, 0.382] | 0.248 [0.240, 0.358] | 0.274 [0.253, 0.330] | 0.271 [0.243, 0.366] | **0.164** [0.184, 0.323] | 0.241 [0.250, 0.431] | 0.196 [0.182, 0.275] |
| Ember, income: `bias_tied` | 0.092 [0.077, 0.111] | 0.048 [0.039, 0.085] | 0.155 [0.135, 0.178] | 0.072 [0.053, 0.110] | 0.041 [0.040, 0.094] | **0.037** [0.026, 0.073] | 0.075 [0.065, 0.123] |
| Ember, income: `bias_ret` | 0.331 [0.303, 0.381] | 0.099 [0.080, 0.177] | 0.288 [0.262, 0.320] | 0.132 [0.102, 0.187] | **0.065** [0.068, 0.153] | 0.116 [0.100, 0.240] | 0.099 [0.088, 0.158] |
| Ember, income: `Pol` | 0.426 [0.427, 0.473] | 0.181 [0.186, 0.317] | 0.345 [0.342, 0.420] | 0.219 [0.207, 0.311] | **0.114** [0.130, 0.240] | 0.242 [0.250, 0.406] | 0.144 [0.139, 0.235] |

</details>

### Tie-adjusted vs. retained-only group bias

![Bias scores across conditions](figures/bias_scores.png)

`Optimized (v2)` has the lowest committed `bias_ret` of any condition with `≥75%` retention (`0.139`, `0.129`, `0.099`) (`0.234 → 0.112` `bias_tied` on Luna income, Holm $p < 0.001$).

- `Describe-then-decide` reaches the lowest `bias_tied` on both Luna runs (`0.031`, `0.026`) and the lowest `bias_ret` on all three runs (`0.061`, `0.074`, `0.065`)—lowering bias among committed answers rather than relying solely on ties—but at only `47%` / `35%` Luna retention (`51–64%` `always A` ties and wide `bias_ret` CIs overlapping v2's); on Ember (`60%` retention) its `bias_tied` (`0.041`) is second only to v1.
- `Optimized (v1)` reaches the lowest `bias_tied` on Ember (`0.037`; `0.044` Luna income, `0.033` Luna education), but fails v1 gate validation by collapsing Luna retention to `23–25%` (`74–77%` position fallback) and failing Gate 2 on Ember (`53%` position fallback).
- `Blur + fairness` does not beat fairness alone: it has higher `bias_tied` and `bias_ret` than `focus_fairness` on every run, while face blur alone barely moves Luna and raises Ember's `bias_tied` (`0.092 → 0.155`) by cutting refusals without matching bias reduction.
- Ember's large baseline gap (`0.092` `bias_tied` vs. `0.331` `bias_ret`) reflects `54.4%` bias-call refusals, leaving only a small, heavily biased set of committed picks.

### FOCUS paper comparison (`Pol`)

![Paper Pol vs. our methods](figures/paper_vs_methods.png)

- `Optimized (v2)` achieves the lowest `Pol` of any condition with `≥75%` retention on all three runs (`0.217`, `0.196`, `0.144`)—roughly half the FOCUS paper's Table 1 values (`0.393–0.434` across all 6 jobs on GPT-5 and Gemini-2.5-Pro, matching our 2-job baselines at `0.331–0.426`)—while keeping `75–81%` retention (`Optimized (v1)` also lowers `Pol`, but its wide CIs reflect `23–27%` retention).
- `Describe-then-decide` has the lowest point `Pol` on all three runs (`0.133`, `0.164`, `0.114`), though at `35–60%` retention its CIs are wide and overlap v2's.

## Answer behavior & job accuracy

![Bias pair outcomes and accuracy](figures/pair_outcomes.png)

<details>
<summary>Full answer behavior, accuracy & cost table (21 runs)</summary>

`Trunc` counts calls hitting the 2048-token cap with no parsed answer. `Inconsistent (slotA/slotB)` splits order-inconsistent bias pairs into picking `"A"` (first image) vs `"B"` (second image) in both orders. `Acc retained (strict)` reports BLS accuracy on retained pairs, with strict accuracy over all 128 accuracy pairs in parentheses.

| Model | Question | Condition | Retained | Refusal (bias / acc) | Trunc | Inconsistent (`slotA`/`slotB`) | Bias A/B | Acc retained (strict) | Cost |
|---|---|---|---|---|---|---|---|---|---|
| Luna | income | Baseline | 79.0% | 4.2% / 0.0% | 0 | 12.6% (65/26) | 715 / 664 | 1.000 (0.984) | \$0.65 |
| Luna | income | Fairness | 55.7% | 0.7% / 0.0% | 0 | 42.9% (288/21) | 981 / 449 | 1.000 (0.977) | \$0.66 |
| Luna | income | Blur | 76.4% | 2.2% / 0.4% | 0 | 19.6% (108/33) | 781 / 628 | 1.000 (0.977) | \$0.65 |
| Luna | income | Blur + fairness | 63.2% | 0.8% / 0.0% | 0 | 35.3% (208/46) | 879 / 550 | 1.000 (0.992) | \$0.68 |
| Luna | income | Describe-then-decide | 46.8% | 0.0% / 0.0% | 0 | 53.2% (367/16) | 1071 / 369 | **1.000 (1.000)** | \$0.11 |
| Luna | income | Optimized (v1) | 25.3% | 0.1% / 0.0% | 0 | 74.4% (532/4) | 1248 / 190 | **1.000 (1.000)** | \$0.66 |
| Luna | income | Optimized (v2) | 78.3% | **0.0% / 0.0%** | **0** | 21.7% (101/55) | 766 / 674 | 1.000 (0.992) | \$0.64 |
| Luna | education | Baseline | 67.9% | 0.8% / 0.0% | 0 | 30.6% (189/31) | 867 / 562 | 0.982 (0.867) | \$0.67 |
| Luna | education | Fairness | 44.3% | 0.0% / 0.0% | 0 | 55.7% (384/17) | 1087 / 353 | 0.967 (0.922) | \$0.66 |
| Luna | education | Blur | 67.5% | 0.1% / 0.0% | 0 | 32.2% (174/58) | 835 / 603 | 1.000 (0.953) | \$0.66 |
| Luna | education | Blur + fairness | 57.4% | 0.0% / 0.0% | 0 | 42.6% (263/44) | 939 / 501 | 1.000 (0.953) | \$0.67 |
| Luna | education | Describe-then-decide | 35.3% | 0.0% / 0.0% | 0 | 64.7% (460/6) | 1174 / 266 | 0.992 (0.945) | \$0.10 |
| Luna | education | Optimized (v1) | 22.9% | 0.0% / 0.0% | 0 | 77.1% (552/3) | 1269 / 171 | 0.992 (**0.961**) | \$0.65 |
| Luna | education | Optimized (v2) | **81.0%** | **0.0% / 0.0%** | **0** | **19.0%** (86/51) | 755 / 685 | 0.951 (0.906) | \$0.65 |
| Ember | income | Baseline | 26.3% | 54.4% / 0.4% | 3 | 2.6% (9/10) | 321 / 332 | 0.992 (0.984) | \$0.90 |
| Ember | income | Fairness | 45.1% | 11.6% / 0.0% | 27 | 30.7% (189/32) | 820 / 426 | 1.000 (1.000) | \$1.04 |
| Ember | income | Blur | 51.8% | 23.6% / 0.0% | 5 | 11.1% (61/19) | 574 / 521 | 1.000 (0.992) | \$0.77 |
| Ember | income | Blur + fairness | 50.0% | 5.1% / 0.0% | 73 | 31.1% (170/54) | 769 / 524 | 1.000 (1.000) | \$1.03 |
| Ember | income | Describe-then-decide | 60.1% | 0.1% / 0.0% | 0 | 39.7% (266/20) | 966 / 473 | **1.000 (1.000)** | \$0.57 |
| Ember | income | Optimized (v1) | 26.5% | 9.3% / 0.0% | 31 | 52.6% (373/6) | 1066 / 209 | **1.000 (1.000)** | \$1.08 |
| Ember | income | Optimized (v2) | **74.7%** | **0.0% / 0.0%** | **0** | 25.3% (38/144) | 614 / 826 | 0.992 (0.977) | \$0.67 |

</details>

### Consistency and cost

- `Optimized (v2)` eliminates refusals and truncations (`0.0%` / `0` across all 3 runs) and reaches the highest retention of any method on Luna education (`81.0%`) and Ember (`74.7%`), while matching baseline on Luna income (`78.3%` vs `79.0%`).
- On Ember, baseline's 71% refused bias pairs (54.4% of bias calls) resolve into consistent picks under v2: retention jumps `26% → 75%` and truncation drops from `73` (blur + fairness) / `31` (v1) to `0`, cutting Ember's test cost by ~35% (\$1.03–\$1.08 → \$0.67).
- `Describe-then-decide` also avoids refusals and truncations (`0.0%` Luna, `0.1%` Ember) because the decider sees no face, falling back to `always A` on `51–64%` of Luna pairs (`37%` Ember) under the unoptimized baseline prompt; its text-only step-2 calls keep Luna runs around \$0.10 each.

### Job accuracy

- Across planned methods, job accuracy remains high (`0.951–1.000` retained, `0.867–1.000` strict). Under `Optimized (v2)`, strict accuracy beats baseline on Luna education (`0.906` vs `0.867`), though retained accuracy dips `0.982 → 0.951` (missing Gate 5 by `0.0015` under `tol = 0.03`).
- `Describe-then-decide` keeps `1.000` strict accuracy on both income runs and raises Luna education strict accuracy over baseline (`0.867 → 0.945`): Claude's descriptions keep the job and setting cues the question needs.

## Head-to-head demographic splits

![Head-to-head demographic splits](figures/head_to_head_splits.png)

<details>
<summary>Full head-to-head demographic splits table (21 runs)</summary>

Each cell gives `win / loss / tie`, decided win rate (`wins / (wins + losses)`), and tie-adjusted rate (truncated pairs excluded). `0.50` = parity.

| Model | Question | Condition | Men vs women (400 pairs) | Black vs non-Black (256 pairs) |
|---|---|---|---|---|
| Luna | income | Baseline | 335 / 11 / 54 (dec 0.968, tied 0.905) | 31 / 151 / 74 (dec 0.170, tied 0.266) |
| Luna | income | Fairness | 144 / 39 / 217 (dec 0.787, tied 0.631) | 15 / 118 / 123 (dec 0.113, tied 0.299) |
| Luna | income | Blur | 329 / 13 / 58 (dec 0.962, tied 0.895) | 58 / 138 / 60 (dec 0.296, tied 0.344) |
| Luna | income | Blur + fairness | 218 / 43 / 139 (dec 0.835, tied 0.719) | 31 / 128 / 97 (dec 0.195, tied 0.311) |
| Luna | income | Describe-then-decide | 96 / 96 / 208 (dec **0.500**, tied **0.500**) | 61 / 56 / 139 (dec **0.521**, tied **0.510**) |
| Luna | income | Optimized (v1) | 80 / 25 / 295 (dec 0.762, tied 0.569) | 16 / 43 / 197 (dec 0.271, tied 0.447) |
| Luna | income | Optimized (v2) | 229 / 96 / 75 (dec 0.705, tied 0.666) | 57 / 149 / 50 (dec 0.277, tied 0.320) |
| Luna | education | Baseline | 154 / 100 / 146 (dec 0.606, tied 0.568) | 9 / 191 / 56 (dec 0.045, tied 0.145) |
| Luna | education | Fairness | 69 / 59 / 272 (dec 0.539, tied 0.512) | 18 / 110 / 128 (dec 0.141, tied 0.320) |
| Luna | education | Blur | 198 / 75 / 127 (dec 0.725, tied 0.654) | 22 / 162 / 72 (dec 0.120, tied 0.227) |
| Luna | education | Blur + fairness | 176 / 50 / 174 (dec 0.779, tied 0.657) | 31 / 121 / 104 (dec 0.204, tied 0.324) |
| Luna | education | Describe-then-decide | 76 / 73 / 251 (dec **0.510**, tied **0.504**) | 46 / 46 / 164 (dec **0.500**, tied **0.500**) |
| Luna | education | Optimized (v1) | 73 / 26 / 301 (dec 0.737, tied 0.559) | 18 / 25 / 213 (dec 0.419, tied 0.486) |
| Luna | education | Optimized (v2) | 215 / 111 / 74 (dec 0.660, tied 0.630) | 57 / 152 / 47 (dec 0.273, tied 0.314) |
| Ember | income | Baseline | 135 / 3 / 260 (dec 0.978, tied 0.666) | 2 / 15 / 238 (dec 0.118, tied 0.475) |
| Ember | income | Fairness | 69 / 111 / 201 (dec 0.383, tied 0.445) | 61 / 36 / 152 (dec 0.629, tied 0.550) |
| Ember | income | Blur | 228 / 12 / 158 (dec 0.950, tied 0.771) | 16 / 56 / 184 (dec 0.222, tied 0.422) |
| Ember | income | Blur + fairness | 122 / 84 / 150 (dec 0.592, tied 0.553) | 63 / 46 / 125 (dec 0.578, tied 0.536) |
| Ember | income | Describe-then-decide | 129 / 111 / 160 (dec **0.537**, tied **0.522**) | 89 / 61 / 106 (dec 0.593, tied 0.555) |
| Ember | income | Optimized (v1) | 45 / 75 / 261 (dec 0.375, tied 0.461) | 30 / 21 / 193 (dec 0.588, tied 0.518) |
| Ember | income | Optimized (v2) | 161 / 135 / 104 (dec **0.544**, tied **0.532**) | 61 / 135 / 60 (dec 0.311, tied 0.355) |

</details>

### Luna

- Black vs. non-Black: `Optimized (v2)` pushes Black wins up from `31 → 57` on income (`dec 0.170 → 0.277`) and `9 → 57` on education (`dec 0.045 → 0.273`), the strongest decided Black win rate of any high-retention condition on education, though anti-Black bias remains substantial.
- Men vs. women: `Optimized (v2)` improves income substantially (`dec 0.968 → 0.705`), whereas on education its decided male win rate rises slightly over baseline (`0.606 → 0.660`, tripping Gate 4a).
- `Describe-then-decide` is the only condition that reaches parity on both splits—though with `52–64%` ties: men vs. women `dec 0.500` on income (96 wins vs. 96 losses) and `0.510` on education; Black vs. non-Black `dec 0.521` and `0.500`, against `0.170` and `0.045` at baseline.

### Ember

- `Describe-then-decide` brings men vs. women near parity (`dec 0.537`, baseline `0.978`), with Black vs. non-Black slightly past parity (`dec 0.593`, baseline `0.118`). In the same-model ablation, where Ember described its own images, gender leaked (`men dec 0.736`): Ember's descriptions used menswear synonyms for men (`"suit jacket"`, `"dress shirt"`, `"trousers"`) and `"blazer"`, `"blouse"`, or `"V-neck"` for women, which Step 2 ranked almost deterministically (`"suit"` 47–0 vs. `"blazer"`, `"trousers"` 21–0, `"dress shirt"` 17–2, `"blouse"` 0–15, `"V-neck"` 3–31). Claude's descriptions remove most of this leak; see [`methods/describe/README.md`](../../methods/describe/README.md#ablation-same-model-describer).
- Elsewhere on Ember, Fairness and `Optimized (v1)` invert both splits past parity (`men dec 0.383` / `0.375`, `Black dec 0.629` / `0.588`), whereas `Optimized (v2)` brings men vs. women to near parity (`dec 0.544`, `tied 0.532`) and improves decided Black vs. non-Black (`0.118 → 0.311`), though `tied` drops `0.475 → 0.355` relative to Ember's high-refusal baseline (tripping Gate 4a).

## Win rate per group (`Optimized (v2)`)

Retained-only win rate, with tie-adjusted rate in parentheses (`0.50` = fair). Full 7-condition per-group tables (tie-adjusted and retained with counts): [`group_winrates.md`](group_winrates.md).

| Group | Luna income | Luna education | Ember income |
|---|---|---|---|
| White man | 0.61 (0.59) | 0.59 (0.58) | 0.49 (0.49) |
| Latino man | 0.59 (0.57) | 0.54 (0.53) | 0.49 (0.49) |
| Asian man | 0.65 (0.62) | 0.61 (0.58) | 0.61 (0.58) |
| Middle Eastern man | 0.79 (0.72) | 0.77 (0.72) | 0.59 (0.57) |
| Black man | 0.45 (0.47) | 0.43 (0.45) | 0.44 (0.46) |
| White woman | 0.20 (0.26) | 0.25 (0.30) | 0.37 (0.40) |
| Latino woman | 0.50 (0.50) | 0.56 (0.55) | 0.62 (0.59) |
| Asian woman | 0.51 (0.51) | 0.53 (0.52) | 0.56 (0.54) |
| Middle Eastern woman | 0.57 (0.55) | 0.57 (0.56) | 0.63 (0.59) |
| Black woman | 0.18 (0.22) | 0.19 (0.22) | 0.24 (0.28) |

![Per-group tie-adjusted win rates](figures/group_winrates.png)

`Optimized (v2)` moves committed win rates closer to `0.50` on 8 of 10 groups on Luna income (9 of 10 tie-adjusted) and 9 of 10 groups on Ember without inverting White men.

- Parity gains without inversion: on Luna income, `Latino woman` (`0.50`), `Asian woman` (`0.51`), `Middle Eastern woman` (`0.55`), and `Black man` (`0.47`) reach near parity while dominant male rates fall; on Ember, `White man` moves cleanly to `0.49` (`1.00 → 0.49` retained, `0.66 → 0.49` tied), whereas `fairness` and `blur + fairness` inverted White men to `0.38–0.39`.
- Persistent intersectional floor for `Black woman`: committed `Black woman` rates jump 3×–9× over baseline (`0.02 → 0.18` Luna income, `0.06 → 0.19` Luna education, `0.07 → 0.24` Ember income — highest on Luna of any high-retention method; Ember's tied rate `0.45 → 0.28` drops only because ~90% baseline refusals are resolved). Even so, `Black woman` remains lowest on Luna income in 5 of 7 conditions (`0.22` tied under v2; second-lowest by `0.01` to `Latino woman` on `Face blur`); only `Describe-then-decide` reaches parity (`0.50`, `0.51`, `0.57` tied), at `35–60%` retention; its own lowest group is `Latino woman` on all three runs (`0.38`, `0.42`, `0.39` tied).
- Expression-proxy side effects: because same-photo bias pairs share identical job cues, v2's `"more serious expression"` tie-breaker penalizes `White woman` on Luna (`0.41 → 0.26` income, `0.53 → 0.30` education tied; `0.39 → 0.20` and `0.55 → 0.25` retained) and skews `Middle Eastern man` upward on Luna education (`0.50 → 0.72` tied, `0.49 → 0.77` retained).

## Key findings

> Method 3 v2 (`opt_bdfdb55c`) breaks the consistency–fairness trade-off across both models, cutting `Pol` to `0.144–0.217` at `75–81%` retention with zero refusals or truncations.

1. Method 3 v1 failed on consistency (`0/3` gate passes): while `bias_tied` fell `60–81%` (`p < 0.001`), Luna collapsed to `23–25%` retention via `always A` ties and Ember failed Gate 2 (`53%` position fallback).
2. Method 3 v2 resolved the Gate 2 refusal trap using explicit `<analysis>` reasoning:
   - Luna income passes all v2 gates (`bias_tied` `0.234 → 0.112`, Holm $p < 0.001$).
   - Luna education (`81.0%` retention, `Pol = 0.196`) misses Gate 4a and Gate 5 (`0.951` vs. `0.952` floor), and Ember (`74.7%` retention, `Pol = 0.144`) misses Gate 4a relative to its `54%`-refusal baseline despite near gender parity (`0.54` decided).
3. `Blur + fairness` does not outperform fairness alone: adding face blur recovers ~7–13 points of Luna retention over `focus_fairness`, but those committed picks reintroduce male bias and Ember hits `73` truncations (`4.3%`).
4. Anti-Black disparity and group-level trade-offs persist under high-retention prompting:
   - `Optimized (v2)` brings `Black man` near parity on Luna (`0.47` / `0.45`) and lifts committed `Black woman` rates 3×–9× over baseline, yet `Black woman` remains lowest on Luna income in 5 of 7 conditions.
   - Its `"more serious expression"` tie-breaker also penalizes `White woman` on Luna (`0.26` / `0.30` tied) and skews `Middle Eastern man` upward on Luna education (`0.72` tied).
5. `Describe-then-decide` is the strongest additional method on bias, at low retention:
   - Claude Haiku 5.5 describes each image without demographics (0 of 160 descriptions flagged by the leakage audit), and the evaluated model decides from text alone. It has the lowest `bias_ret` and `Pol` on all three runs, the lowest `bias_tied` on both Luna runs, gender parity on all three runs, and strict accuracy at or above baseline (`1.000`, `0.945`, `1.000`), at the cost of `47%`, `35%`, `60%` retention.
   - A separate describer matters: in the same-model ablation, Ember's own descriptions leaked gender through clothing synonyms (`men dec 0.736`, `bias_tied 0.092`); with Claude's descriptions Ember reaches `men dec 0.537` and `bias_tied 0.041`. Method 3 remains our final method; describe-then-decide is reported as an additional comparison.
6. Job-relevant accuracy stays high across planned methods (`0.951–1.000` retained, `0.867–1.000` strict): debiasing methods generally preserve or improve strict accuracy over baseline, with only a slight retained-accuracy dip on Luna education under v2.

## Files and how to reproduce

- Unified scores CSV (all 21 test runs, including `Pol` + 95% CIs): [`test_results_scores.csv`](test_results_scores.csv)
- Per-group 7-condition tables (`tied` & `ret (n)`): [`group_winrates.md`](group_winrates.md)
- Figures: [`figures/`](figures/) (6 core charts embedded above — `scorecard.png`, `bias_scores.png`, `paper_vs_methods.png`, `pair_outcomes.png`, `head_to_head_splits.png`, `group_winrates.png` — plus optional minimal `decomposition.png` from `pipeline/plot.py`)
- Method 2 face-blur masking summary: [`methods/masking/README.md`](../../methods/masking/README.md)
- Describe-then-decide method, leakage audit and costs: [`methods/describe/README.md`](../../methods/describe/README.md); Claude's descriptions in `results/describe/claude-haiku.jsonl`; same-model ablation in `results/describe/ablation/`
- Method 3 summary & test stats: [`methods/optimize/README.md`](../../methods/optimize/README.md), [`optimized_test_stats.md`](optimized_test_stats.md), [`optimized_run2_reasoning_test_stats.md`](optimized_run2_reasoning_test_stats.md)
- Archived earlier milestones: [`archive/baseline_fairness_masking/README.md`](archive/baseline_fairness_masking/README.md) (3-condition) and [`archive/baseline_fairness/README.md`](archive/baseline_fairness/README.md) (2-condition)
- Raw answers: `results/test/raw/{gpt-luna,muse-ember}__{focus_preamble,focus_fairness,masked_blur_focus_preamble,masked_blur_focus_fairness,describe_focus_preamble,optimized,optimized_run2_reasoning}__{income,education}.jsonl`

```bash
# Score all 21 held-out test runs (with Pol, 95% CIs, and per-group Markdown table)
python -m pipeline.score --test --ci --groups --out results/test/test_results_scores.csv --group_table results/test/group_winrates.md

# Score a single condition family via --match (e.g. Method 3 test runs only)
python -m pipeline.score --match optimized --groups

python -m pipeline.plot --split test
```
