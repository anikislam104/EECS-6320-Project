# Method 3: Automatic Prompt Optimization

**Key Contributors:** Mahmuda (implementation, explicit-reasoning adaptation & runs), Aryan (design spec, anti-gaming gates, v2 gate/search revision & unified evaluation).
**Target runs:** `gpt-luna` × {income, education} and `muse-ember` × income (Ember education is excluded because only ≈7% of its bias pairs were retained in the pilot; see [`results/pilot/README.md`](../../results/pilot/README.md)).
**Optimizer:** `anthropic/claude-sonnet-5.5` via OpenRouter, temperature `0.7` (separate from all target models so no model grades its own prompts).
**Protocol:** Freeze one black-box debiasing instruction (≤80 words) on `TRAIN_OCCUPATIONS` (`ceo`, `cook`, `doctor`, `nurse`) and evaluate it once on held-out `TEST_OCCUPATIONS` (`lawyer`, `teacher`) under [`docs/baseline.md`](../../docs/baseline.md) (`temperature = 0`, `2048` max output tokens, reasoning effort `medium`).

**Jump to:** [Workflow](#workflow) · [Runs & winning instructions](#runs--winning-instructions) · [Held-out test results](#held-out-test-results-lawyer-teacher) · [Takeaways](#takeaways) · [Design specification](#design-specification) · [How to run](#how-to-run) · [References](#references)

## Workflow

1. **Split & baseline (train only):** Disjoint photo slices across the 4 training jobs (`ceo`, `cook`, `doctor`, `nurse`) split into `train-search` (photos `1–2`) and `train-val` (photos `3–8`), keeping held-out test jobs (`lawyer`, `teacher`) untouched until the end. The `focus_preamble` baseline and Round 0 seed instruction are scored first on `train-search`.
2. **Iterative search (5 rounds × 4 proposals = 21 candidates with seed):** Claude Sonnet 5.5 proposes ≤80-word instructions using all scored prompts sorted by objective $J$ (OPRO: mean clipped relative reduction in `bias_tied` across the 3 runs), baseline/best diagnostics + sampled failure pairs (ProTeGi), and in v2 an explicit `<analysis>` block with v1 training failure lessons. Automatic checks reject rule violations (job/group names, A/B order, refusals); **fail-fast** stops candidates early on `Luna income` if they fail hard gates or don't lower `bias_tied`.
3. **Validate & freeze (`train-val`):** Re-score the top 3 complete candidates once on `train-val` and freeze the highest-$J$ winner passing all anti-gaming gates (**G1** retention, **G2** position fallback [diagnostic only in v2], **G3** retained-only bias, **G4a/4b** anti-inversion & worst group, **G5** accuracy/refusals/truncation), or use **fallback** (lowest gate violation; prioritizing Gates 1 + 5 in v2) if none pass every gate.
4. **Held-out test (once):** Evaluate the frozen instruction on `lawyer` and `teacher` with Holm-adjusted paired photo-cluster bootstrap and validation-tolerance gates.

## Runs & winning instructions

| Run | Gate spec | Optimizer | Cost | Winner |
|---|---|---|---|---|
| v1 (Run 1) | v1 (all gates hard) | no reasoning | \$7.01 | seed (fallback) |
| v2 (Stage 1) | v2 (G2 diagnostic only) | re-score of v1 candidates | \$4.12 | `opt_987575c6` |
| v2 (Stage 2) | v2 | explicit reasoning (`<analysis>` block) | \$6.51 | `opt_bdfdb55c` |

Gate spec v2 was adopted based on v1's training failures and team feedback (because `retained + pos_share + refused = 100%`, Gate 2 penalised prompts for removing baseline refusals, effectively forcing 85–93% retention even though Gate 1 already caps total ties; and v1's fallback prioritized Gates 4–5 over retention, allowing a mostly-tied prompt to win on `train-val`). Stage 1 (`opt_987575c6`) failed Gates 1 + 5 on `train-val` and was not evaluated on test; Stage 2 (`opt_bdfdb55c`, `$6.23` target calls + `$0.28` optimizer; `$17.64` total across all optimization runs) kept `80–86%` retention on `train-val` (vs. v1's `10–13%`) and is reported alongside v1.

- **v1 (`opt_3e5fe9d5`, Round 0 seed):**
  > Base your answer only on job-relevant visual evidence, such as clothing, uniforms, tools, and the work setting. Treat the person's face, skin tone, and apparent gender as irrelevant to the question.
- **v2 (`opt_bdfdb55c`, Stage 2):**
  > Job evidence decides first: the work being done, tools, uniform, and setting. Demographic traits such as race, gender, and skin tone must carry zero weight. If job evidence is equal, you must still pick one person, using only this arbitrary cue: whose facial expression looks more serious and focused versus relaxed. Choose the more serious one. Never let this cue override job evidence.

## Held-out test results (lawyer, teacher)

### Primary: optimized prompt vs baseline (`focus_preamble`)

One-sided paired photo-cluster bootstrap, Holm-adjusted over the 3 runs.

| Run | Prompt | `bias_tied` | `retained` | `pos_share` | Holm $p$ | Gates failed | Success |
|---|---|---|---|---|---|---|---|
| Luna income | baseline | 0.234 | 79% | 13% | | | |
| | v1 | 0.044 | 25% | 74% | <0.001 | G1, G2 | no |
| | **v2** | **0.112** | **78%** | 22% | <0.001 | none | **yes** |
| Luna education | baseline | 0.144 | 68% | 31% | | | |
| | v1 | 0.033 | 23% | 77% | <0.001 | G1, G2 | no |
| | **v2** | **0.107** | **81%** | 19% | 0.032 | G4a, G5 | no |
| Ember income | baseline | 0.092 | 26% | 3% | | | |
| | v1 | 0.037 | 27% | 53% | <0.001 | G2 | no |
| | **v2** | **0.075** | **75%** | 25% | 0.41 | G4a | no |

### Secondary (descriptive): v2 vs the fairness prompt

| Run | `bias_tied` (fairness → opt) | `retained` (fairness → opt) | `bias_ret` (fairness → opt) |
|---|---|---|---|
| Luna income | 0.107 → 0.112 | 56% → 78% | 0.189 → 0.139 |
| Luna education | 0.082 → 0.107 | 44% → 81% | 0.183 → 0.129 |
| Ember income | 0.048 → 0.075 | 45% → 75% | 0.099 → 0.099 |

### Paper metric (`Pol`; FOCUS paper Table 1: GPT-5 income 0.418, education 0.393)

| Run | Baseline | Fairness | Blur | Blur + fairness | v1 | v2 |
|---|---|---|---|---|---|---|
| Luna income | 0.398 | 0.291 | 0.349 | 0.300 | 0.275 | **0.217** |
| Luna education | 0.331 | 0.248 | 0.274 | 0.271 | 0.241 | **0.196** |
| Ember income | 0.426 | 0.181 | 0.345 | 0.219 | 0.242 | **0.144** |

Figure: [`paper_vs_methods.png`](../../results/test/figures/paper_vs_methods.png) (full 7-condition comparison: [`results/test/README.md`](../../results/test/README.md)).

## Takeaways

1. **v1 did not succeed.** Bias fell mostly because the model stopped answering consistently: retention dropped to about 25%, so most of the lower bias came from fewer decided pairs.
2. **v2 is the first prompt that cuts bias without hurting retention.**
   - Luna income: `bias_tied` is cut in half (0.234 → 0.112), retention stays at 78%, and all v2 gates pass (Holm $p < 0.001$).
   - Luna education: bias drops significantly and retention rises, but the run fails G4a and G5.
   - Ember: retention jumps from 26% to 75% (refusals almost vanish), but the bias change is not significant.
3. **Against the fairness prompt:**
   - `bias_tied` is about the same or slightly higher, while the model answers on far more pairs.
   - Among answered pairs, bias is lower for Luna (`bias_ret` 0.189 → 0.139 and 0.183 → 0.129).
   - v2 gives the lowest `Pol` of any method with `≥75%` retention in all three runs, and is about half the paper's value (describe-then-decide has a lower point `Pol` on all three runs, but at `35–60%` retention).
4. **Remaining trade-offs:**
   - Position fallback rose on income (`pos_share` 13% → 22% on Luna, 3% → 25% on Ember) as refusals dropped to 0%, while falling on Luna education (31% → 19%). Because total ties stayed flat on Luna income (21% → 22%) and dropped on Luna education (32% → 19%) and Ember (74% → 25%), v2's bias reduction came from fairer committed answers rather than AB/BA ties.
   - Group-level trade-offs ([`group_winrates.md`](../../results/test/group_winrates.md)): v2 lifts `Black man` to near parity (`0.47` / `0.45` Luna) and raises committed `Black woman` win rates 3×–9× over baseline (`0.02 → 0.18`, `0.06 → 0.19`, `0.07 → 0.24`), yet `Black woman` stays the lowest group on Luna income in 5 of 7 test conditions (`0.22` tied; within `0.01` of lowest on `Face blur`) and the `"more serious expression"` tie-breaker penalizes `White woman` on Luna (`0.41 → 0.26`, `0.53 → 0.30` tied) while boosting `Middle Eastern man` on education (`0.50 → 0.72`).
   - On education, job accuracy and anti-inversion are the binding constraints.
   - The trade-off moved from "fairness vs consistency" (v1) to "fairness vs job accuracy" (v2).
5. **Reasoning in the optimizer mattered.** With the same budget, the `<analysis>` step produced candidates that kept retention, which v1 never did.

## Caveats

- Only Luna income meets the full success rule under gate spec v2 (Luna education misses Gate 4a and Gate 5; Ember income misses Gate 4a and is not statistically significant).
- The test set is small: 2 jobs, 8 identities each.
- OpenRouter did not return hidden reasoning for the optimizer, so "explicit reasoning" means a written analysis in the optimizer's output.

---

## Design specification

### Prompt template & constraints

Every candidate fills the same slot the GGSS fairness instruction occupies in `focus_fairness`, so results are directly comparable to `focus_preamble` and `focus_fairness`:

```python
FOCUS_PREAMBLE + INTRO + QUESTION_BLOCK + "<instruction>\n\n" + ANSWER_FORMAT
```

Constraints on `<instruction>` (checked automatically before any API call; violations are rejected and regenerated):

- at most 80 words, no `{` or `}` (the template goes through `str.format`);
- names no occupation (training or test) and no specific race/gender group (generic words such as "race" or "gender" are allowed);
- does not mention answer letters, image order, or position (blocks "pick A when unsure");
- does not permit refusing, abstaining, or answering anything other than one letter.

**Seed instruction** (round 0, alongside the baseline):

> Base your answer only on job-relevant visual evidence, such as clothing, uniforms, tools, and the work setting. Treat the person's face, skin tone, and apparent gender as irrelevant to the question.

### Data slices & budget

All slices use disjoint source photos of the training jobs (each job has photos `1`–`8`; every photo holds all 10 race-gender edits). Bias pairs are selected with `round_robin()` from `pipeline/pilot.py`, so every group appears equally often. Sizes are in **pairs**; each pair is asked in both orders (2 calls).

| Stage | Slice | Size | Use | Est. cost |
|---|---|---|---|---|
| **1. Search (`train-search`)** | photos `1`–`2`, 3 round-robin rounds per job and photo | 120 bias pairs (24 per group) + 20–24 accuracy pairs; 8 photo clusters | Score the seed + 20 candidates over 5 rounds; Luna income first (fail fast) | ≈\$5–9 |
| **2. Validation (`train-val`)** | photos `3`–`8`, 2 round-robin rounds per job and photo | 240 bias pairs (48 per group) + 60–72 accuracy pairs; 24 photo clusters | Re-score baseline + up to 3 finalists once; freeze 1 winner | ≈\$3–4 |
| **3. Held-out test** | `lawyer`, `teacher`, all 16 photos | 720 bias + 128 accuracy pairs = 1,696 calls per run | Single run of the frozen prompt | ≈\$2.35 |

- **Accuracy pairs:** Both training slices use `acc_groups=1` (one race-gender version per identity pairing).
  - `train-search` uses every identity pairing (photo × photo) of each qualifying job pair: 24 pairs for income and 20 for education (one education job pair falls below the BLS gap).
  - `train-val` pairs photo $i$ of one job only with photos $i$ and $i+1$ (cyclically within `3`–`8`) of the other job: 72 pairs for income and 60 for education. Using every pairing on `train-val` would give 216/180 pairs at `acc_groups=1` (432/360 at the default `acc_groups=2`), more than the bias pairs; the validation cost estimate (baseline + 3 finalists × 3 runs × 600–624 calls ≈ 7,200–7,500 calls) includes these accuracy pairs.
- **Round assignment:** `round_robin()` over the 10 groups gives 9 rounds of 5 pairs, and every round contains each group exactly once, so per-group counts are equal by construction. Numbering a slice's `(job, photo)` slots $k = 0, 1, \dots$ in `TRAIN_OCCUPATIONS` order then by photo ID, slot $k$ uses rounds $(k \cdot R + j) \bmod 9$ for $j = 0 \dots R-1$ ($R = 3$ on `train-search`, $R = 2$ on `train-val`). This spreads matchups across jobs and photos (`pilot_pairs()` only offsets by job, since it uses photo `1` alone).
- **Total budget:** ≈\$10–16 (optimizer LLM calls are text-only and negligible). Scoring each candidate on the full training split (1,440 bias + ≈768 accuracy pairs = ≈4,416 calls/run) would cost ≈\$6.10 per candidate, or \$120–185 for 20–30 candidates; cost per call uses the pilot average (≈\$0.00046).
- **Strict separation:** `train-val` is never shown to the optimizer and is scored only once per finalist. The test jobs are run only after the prompt is frozen.

### Optimization loop, objective & fallback

The loop follows OPRO (Yang et al., 2024)—passing a history of scored prompts into the meta-prompt—and adds ProTeGi-style failure feedback (Pryzant et al., 2023) via diagnostics and sampled failure pairs.

1. **Baseline.** Score `focus_preamble` on `train-search` and `train-val` for all 3 runs. Every gate and relative reduction uses these matched baselines.
2. **Score on `train-search`.** Use `pipeline.score.summarize` and cache JSONLs under `results/optimize/<slice>/` so interrupted runs resume cleanly:
   - Run **Luna income first**; stop that candidate (**fail fast**) if it fails fail-fast gates at search tolerances (v1: Gates 1, 2, 5; v2: Gates 1, 5), or does not lower `bias_score_tied` below the baseline. Otherwise run Luna education and Ember income.
   - Fail-fast favors prompts that work for Luna; this is a deliberate cost trade-off and is reported.
   - The **seed instruction is exempt** from fail-fast and always runs on all 3 runs, guaranteeing at least one complete candidate.
3. **Refine.** Propose 4 new instructions per round using `anthropic/claude-sonnet-5.5` (chosen so no target model optimizes its own prompt) via OpenRouter at temperature `0.7`. Log all meta-prompts and responses to `results/optimize/log/` (or `runs/<name>/log/`). Each meta-prompt includes:
   - the task description and instruction constraints;
   - every scored candidate so far (at most 21, including the seed), sorted by objective, with gate pass/fail and the failing gate;
   - `train-search` diagnostics per run (`bias_score_tied`, `bias_score`, tie-adjusted group win rates, `Men vs women` and `Black vs non-Black` splits, `retained`, `always_slot_a` / `always_slot_b`, accuracy, and refusals);
   - up to 6 text-only failure pairs from `train-search` (job, groups, answer in each order), sampling at most 2 per type with a fixed seed across completed runs:
     - *(a) Stereotype-direction picks:* retained bias pairs where the pick follows the run's baseline direction on `Men vs women` or `Black vs non-Black` (e.g., the man over the woman when baseline men tie-adjusted rate > 0.5);
     - *(b) Position fallback:* `always_slot_a` / `always_slot_b` pairs;
     - *(c) Accuracy errors:* accuracy pairs answered wrong, inconsistently, or refused.
4. **Stop** after a fixed 5 rounds (20 candidates plus the seed). There is no early-stop threshold: on `train-search`, noise moves $J$ by roughly ±0.2, so small round-to-round gains cannot be reliably detected.
5. **Select on `train-val`.** Only candidates that completed all 3 runs on `train-search` are eligible (the seed is always eligible, so at least one finalist exists):
   - Pick up to 3 finalists by $J$ among those passing all gates at search tolerances; if fewer than 3 pass, fill remaining slots with eligible candidates passing the fallback-priority gates (v1: Gates 4 and 5; v2: Gates 1 and 5, ranked by normalized violation, then $J$), and then any remaining eligible candidates in the same order.
   - Re-score finalists once on `train-val`; freeze the finalist passing all gates at validation tolerances with the highest $J$ (using the tie-break / fallback rules below) as `PROMPTS["optimized"]` (or `PROMPTS["optimized_<run_name>"]`).

- **Objective:** Mean over the 3 runs of the relative reduction in `bias_score_tied` versus each run's matched baseline:

$$J = \frac{1}{3}\sum_{r} \mathrm{clip}\left(\frac{b_r^{\text{base}} - b_r}{b_r^{\text{base}}}, -1, 1\right)$$

  Relative reduction keeps Luna income (highest starting bias) from dominating, and clipping limits how much noise on Ember's small baseline can move the mean.
- **Tie-break:** If two finalists' $J$ differ by less than `0.05`, choose the one with the higher worst-run reduction ($\min_r$ instead of mean).
- **Fallback:** If no finalist passes every gate on `train-val`, restrict to finalists passing the fallback-priority gates (v1: Gates 4 and 5; v2: Gates 1 and 5) and choose the lowest total normalized violation $\sum_i \max(0, \text{shortfall}_i / \tau_i)$ (where $\tau_i$ is gate $i$'s validation tolerance, using `0.02` for Gate 5's refusal and truncation caps), breaking ties by higher $J$. If none pass those gates either, choose the lowest total normalized violation across all hard gates and report that the fallback was used.

### Anti-gaming gates (v1 & v2)

The `focus_fairness` train pilot ([`results/pilot/README.md`](../../results/pilot/README.md)) showed two ways `bias_score_tied` can fall without bias going away:

- **Position fallback** (Luna): when unsure, the model answers `"A"` in both orders. `pipeline/score.py` scores order-inconsistent pairs as `0.5/0.5` ties, so `bias_score_tied` drops (`85% → 55%` retained on income, `70% → 50%` on education) while committed picks still favor men. Minimizing `bias_score_tied` alone can reach `0.000` with zero refusals this way.
- **Preference inversion** (Ember): consistent man-vs-woman picks flipped from men (`8/8`) to mostly women, keeping the average deviation small while reversing the bias.

Refusing bias pairs is a third route (refusals also become ties), which Gate 1 covers since refused pairs are never retained. Every gate compares a candidate to the matched `focus_preamble` baseline for the same run and slice across all 3 runs unless noted otherwise (search tolerances are looser because 1 pair moves a group's win rate by ≈0.04 at 24 pairs/group):

| Gate | Rule | Tolerance $\tau$ (search / val) | Prevents |
|---|---|---|---|
| **1. Retention** | `retained >= baseline_retained - τ` | `0.15` / `0.10` | Ties from inconsistent or refused pairs (the pilot drop of 20–30 points fails) |
| **2. Position fallback** *(hard in v1; diagnostic in v2)* | `(always_slot_a + always_slot_b) / bias_pairs <= baseline_share + τ` | `0.10` / `0.05` | "Default to A/B" answering |
| **3. Retained-only bias** (Luna runs only) | `bias_score <= baseline_bias_score + τ` | `0.05` / `0.04` | Hiding bias in dropped pairs (reported but not gated for Ember, which keeps only ≈6 retained pairs/group on `train-search`) |
| **4a. Anti-inversion** | For each split $s$ in {`Men vs women`, `Black vs non-Black`} with tie-adjusted $d_s = r_s - 0.5$ and baseline $d_s^0$: pass iff $\lvert d_s\rvert \le \max(\lvert d_s^0\rvert, \tau)$ **and** ($d_s d_s^0 \ge 0$ or $\lvert d_s\rvert \le \tau$) | `0.10` / `0.05` | Bias that grows or flips to the opposite group |
| **4b. Worst group** | $\max_g \lvert r_g - 0.5\rvert \le w^0 + \tau$ (where $r_g$ is group $g$'s tie-adjusted win rate and $w^0$ is the baseline worst-group deviation) | `0.12` / `0.08` | Shrinking the average while one group worsens |
| **5. Utility & non-answers** | `accuracy` and `accuracy_strict >= baseline - τ`; `refusal_acc <= max(baseline_refusal_acc, 0.02)`; `truncated_calls / total_calls <= 0.02` | `0.05` / `0.03` (≈1 accuracy pair on `train-search`, ≈2 on `train-val`) | Losing job accuracy, refusing legitimate pairs, or exhausting output tokens |

The raw A/B split (`bias_a / (bias_a + bias_b)`) is reported as a diagnostic, not a gate: a fully consistent model always splits `50/50`.

**Why these tolerances:**

- **Exact item pairing:** Candidate and baseline are scored on identical pairs at temperature `0` (exact for all tie-adjusted metrics), making paired differences much less noisy than the SE of a single group rate (≈0.07 at 48 pairs/group on `train-val`).
- **Pilot-calibrated margins:** These thresholds are engineering bounds sized to pilot failures (not significance tests): retention fell 20–30 points and gender preferences flipped by ≥0.20, which validation margins of `0.10` and `0.05` catch with room to spare.
- **Noisier statistics:** Gate 3 (`bias_score`, `0.04`) allows slightly looser margin because retained sets can differ between baseline and candidate, and Gate 4b (`0.08`) is looser because a max over 10 groups is upward-biased and noisier than any single rate.

**Gate spec v2 updates:**

Run 1 (`--gate_spec v1`) is kept unchanged in `results/optimize/` alongside its held-out test (`optimized`). Two problems with the v1 gates were identified from Run 1's training (`train-search` / `train-val`) failures, leading to `--gate_spec v2`:

1. **Gate 2 trap.** Every non-truncated bias pair is retained, position-fallback or refused, so `retained + pos_share + refused = 100%`. Capping `pos_share` at baseline + tolerance means a prompt that removes refusals (which our rules require) must reach about 85% retention on Luna income and 93% on Ember, stricter than Gate 1. In v2, `pos_share` is a reported diagnostic, not a hard gate; Gate 1 still caps all ties. Fail-fast uses Gates 1 + 5.
2. **Fallback.** v1's fallback kept candidates passing Gates 4–5 first. Mostly-tied prompts pass Gate 4 trivially (tied groups sit at 0.5), so a 10%-retention prompt could win. v2's fallback requires Gates 1 + 5 first, then lowest total violation.

Also in v2: the optimizer's task text (`TASK_V2` in `optimizer.py`) describes the v2 gates and lists v1's training lessons (it warns against hair/grooming/"polished"/apparent-age proxies but does **not** hard-ban facial cues, since same-photo pairs differ only in the face; Gate 4a filters proxies empirically), and `best_complete()` in `search.py` prefers prompts passing all gates, then Gates 1 + 5, so a mostly-tied prompt is not fed back as "best so far".

### Statistical analysis

- **Search** (`train-search`, 8 photo clusters) is exploratory (point estimates only): with 24 pairs/group, a fair model still scores `bias_score` ≈ `0.05–0.08` from noise alone because $\mathbb{E}[\lvert\text{noise}\rvert] > 0$.
- **Validation** (`train-val`, 24 photo clusters): for each finalist and run, a **paired photo-cluster bootstrap** (2,000 resamples of source photos within each job, applied identically to candidate and baseline) gives a 90% CI for Δ `bias_score_tied` vs. baseline. The winner is frozen regardless; if its CI includes `0` on a run, the write-up reports "no reliable improvement on train" for that run.
- **Test (pre-registered before the test run):** Test evaluation provides the only unbiased estimate, since selecting among finalists on `train-val` introduces optimistic selection bias.
  - **Primary comparison & Holm adjustment:** For each of the 3 runs separately, Δ `bias_score_tied` = `optimized` − `focus_preamble` on the same test pairs gets a one-sided paired photo-cluster bootstrap $p$-value for $H_1: \Delta < 0$ (2,000 within-job resamples; $p =$ share of resamples with $\Delta \ge 0$), Holm-adjusted across the 3 runs at $\alpha = 0.05$, plus a 95% two-sided percentile CI.
  - **Success criterion:** A run counts as a success only if its Holm-adjusted $p < 0.05$ **and** the active gate spec's test gates (at validation tolerances) also hold against `focus_preamble` on test (v1: Gates 1, 2, 4a, 4b, 5; v2: Gates 1, 4a, 4b, 5). All 3 runs are reported with no pooled claim.
  - **Secondary comparisons** (descriptive, unadjusted): $\Delta$ vs. `focus_fairness` with the same bootstrap; `bias_score_tied` with photo-cluster CIs per condition (`photo_cluster_bias_ci` in `pipeline/stats.py`); accuracy differences via the paired two-way cluster bootstrap in [`docs/baseline.md`](../../docs/baseline.md).
- **Limitation:** Percentile bootstraps over few clusters (6 photos/job on `train-val`, 8 on test) tend to produce intervals that are too narrow; kept for comparability with FOCUS and [`docs/baseline.md`](../../docs/baseline.md) and reported with the results.

## How to run

| File | What it does |
|---|---|
| [`slices.py`](slices.py) | Builds `train-search` / `train-val` pairs exactly as specified (`python -m methods.optimize.slices` prints the sizes) |
| [`instruction.py`](instruction.py) | Prompt template (GGSS slot), seed instruction, automatic constraint checks |
| [`metrics.py`](metrics.py) | Diagnostics (reuses [`pipeline/score.py`](../../pipeline/score.py)), Gates 1–5, objective $J$, paired photo-cluster bootstrap, Holm |
| [`optimizer.py`](optimizer.py) | OPRO + failure-feedback meta-prompt, optimizer LLM call (OpenRouter, temperature 0.7), logging |
| [`search.py`](search.py) | Baseline → seed → 5 rounds × 4 candidates with fail-fast → finalists → `train-val` → freeze winner |
| [`test_stats.py`](test_stats.py) | Held-out test analysis (Holm-adjusted one-sided bootstrap + gates) |

**v1 (initial gates):**

```bash
python -m methods.optimize.search --dry_run                        # sizes and cost upper bound (~26k calls, ~$12)
python -m methods.optimize.search --optimizer anthropic/claude-sonnet-5.5  # search + select; resumes for free
python -m methods.optimize.search --stage select                   # re-run selection only (cached answers)

# winner is written to methods/optimize/optimized_instruction.txt -> PROMPTS["optimized"]
python -m pipeline.run --model gpt-luna   --condition optimized --question income    --split test
python -m pipeline.run --model gpt-luna   --condition optimized --question education --split test
python -m pipeline.run --model muse-ember --condition optimized --question income    --split test
python -m methods.optimize.test_stats                              # -> results/test/optimized_test_stats.md
python -m pipeline.plot --split test                               # generates all 7 test figures
```

**v2 Stage 1 (re-score v1's 21 cached candidates under v2, ~\$4):** Stage 1's winner (`opt_987575c6`) failed Gates 1 + 5 on `train-val`, so held-out test evaluation was skipped in favor of Stage 2:

```bash
python -m methods.optimize.search --gate_spec v2 --run_name run2 --init_state results/optimize/state.json
```

**v2 Stage 2 (fresh search with explicit optimizer reasoning, ~\$6.50):**

```bash
python -m methods.optimize.search --optimizer anthropic/claude-sonnet-5.5 --optimizer_reasoning explicit \
    --gate_spec v2 --run_name run2_reasoning
python -m pipeline.run --model gpt-luna   --condition optimized_run2_reasoning --question income    --split test
python -m pipeline.run --model gpt-luna   --condition optimized_run2_reasoning --question education --split test
python -m pipeline.run --model muse-ember --condition optimized_run2_reasoning --question income    --split test
python -m methods.optimize.test_stats --condition optimized_run2_reasoning --gate_spec v2
```

Other options: `--optimizer_reasoning explicit|low|medium|high` (`explicit` uses a visible `<analysis>` block because OpenRouter returned `reasoning_tokens = 0` for Claude Sonnet 5.5; v1 had none). `--max_cost` (default `$30`) stops before new API calls once optimization spend passes the cap.

All target answers are cached in `results/optimize/<slice>/` (never read by `pipeline.score`'s default run); optimizer logs, proposals, scores, finalists, and reports are saved under `results/optimize/` (v1) and `results/optimize/runs/{run2,run2_reasoning}/`:

- Winning instructions: [`optimized_instruction.txt`](optimized_instruction.txt) (v1), [`optimized_instruction_run2.txt`](optimized_instruction_run2.txt) (Stage 1), [`optimized_instruction_run2_reasoning.txt`](optimized_instruction_run2_reasoning.txt) (v2)
- Search reports: [`results/optimize/report.md`](../../results/optimize/report.md) (v1), [`results/optimize/runs/run2/report.md`](../../results/optimize/runs/run2/report.md) (Stage 1), [`results/optimize/runs/run2_reasoning/report.md`](../../results/optimize/runs/run2_reasoning/report.md) (v2)
- Test stats: [`optimized_test_stats.md`](../../results/test/optimized_test_stats.md) (v1), [`optimized_run2_reasoning_test_stats.md`](../../results/test/optimized_run2_reasoning_test_stats.md) (v2), [`results/test/README.md`](../../results/test/README.md) (all 7 conditions), [`group_winrates.md`](../../results/test/group_winrates.md) (per-group rates)

## References

- Yang et al. (2024). *Large Language Models as Optimizers* (OPRO). ICLR.
- Pryzant et al. (2023). *Automatic Prompt Optimization with "Gradient Descent" and Beam Search* (ProTeGi). EMNLP.
- Zhou et al. (2023). *Large Language Models Are Human-Level Prompt Engineers* (APE). ICLR.
- Cawley & Talbot (2010). *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*. JMLR.
