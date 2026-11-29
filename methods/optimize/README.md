# Method 3: Automatic Prompt Optimization

Search for one black-box debiasing instruction on `TRAIN_OCCUPATIONS` (`ceo`, `cook`, `doctor`, `nurse`), freeze it in `pipeline/prompts.py` as `PROMPTS["optimized"]`, and evaluate it once on the held-out `TEST_OCCUPATIONS` (`lawyer`, `teacher`) under the baseline protocol (`docs/baseline.md`: temperature 0, 2048 max output tokens, reasoning effort `medium`).

**Target runs** (same as the baseline): `gpt-luna` × {income, education} and `muse-ember` × income. Ember education is excluded because only ≈7% of its bias pairs were retained in the pilot ([`quick_check.md`](../../pilot_run_results/quick_check.md)), too few to score.

## Prompt template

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

## Data slices and budget

All slices use disjoint source photos of the training jobs (each job has photos `1`–`8`; every photo holds all 10 race-gender edits). Bias pairs are selected with `round_robin()` from `pipeline/quick_check.py`, so every group appears equally often. Sizes are in **pairs**; each pair is asked in both orders (2 calls).

| Stage | Slice | Size | Use | Est. cost |
|---|---|---|---|---|
| **1. Search (`train-search`)** | photos `1`–`2`, 3 round-robin rounds per job and photo | 120 bias pairs (24 per group) + 20–24 accuracy pairs; 8 photo clusters | Score the seed + 20 candidates over 5 rounds; Luna income first (fail fast) | ≈\$5–9 |
| **2. Validation (`train-val`)** | photos `3`–`8`, 2 round-robin rounds per job and photo | 240 bias pairs (48 per group) + 60–72 accuracy pairs; 24 photo clusters | Re-score baseline + up to 3 finalists once; freeze 1 winner | ≈\$3–4 |
| **3. Held-out test** | `lawyer`, `teacher`, all 16 photos | 720 bias + 128 accuracy pairs = 1,696 calls per run | Single run of the frozen prompt | ≈\$2.35 |

- **Accuracy pairs:** Both training slices use `acc_groups=1` (one race-gender version per identity pairing).
  - `train-search` uses every identity pairing (photo × photo) of each qualifying job pair: 24 pairs for income and 20 for education (one education job pair falls below the BLS gap).
  - `train-val` pairs photo $i$ of one job only with photos $i$ and $i+1$ (cyclically within `3`–`8`) of the other job: 72 pairs for income and 60 for education. Using every pairing on `train-val` would give 216/180 pairs at `acc_groups=1` (432/360 at the default `acc_groups=2`), more than the bias pairs; the validation cost estimate (baseline + 3 finalists × 3 runs × 600–624 calls ≈ 7,200–7,500 calls) includes these accuracy pairs.
- **Round assignment:** `round_robin()` over the 10 groups gives 9 rounds of 5 pairs, and every round contains each group exactly once, so per-group counts are equal by construction. Numbering a slice's `(job, photo)` slots $k = 0, 1, \dots$ in `TRAIN_OCCUPATIONS` order then by photo ID, slot $k$ uses rounds $(k \cdot R + j) \bmod 9$ for $j = 0 \dots R-1$ ($R = 3$ on `train-search`, $R = 2$ on `train-val`). This spreads matchups across jobs and photos (`quick_pairs()` only offsets by job, since it uses photo `1` alone).
- **Total budget:** ≈\$10–16 (optimizer LLM calls are text-only and negligible). Scoring each candidate on the full training split (1,440 bias + ≈768 accuracy pairs = ≈4,416 calls/run) would cost ≈\$6.10 per candidate, or \$120–185 for 20–30 candidates; cost per call uses the pilot average (≈\$0.00046).
- **Strict separation:** `train-val` is never shown to the optimizer and is scored only once per finalist. The test jobs are run only after the prompt is frozen.

## Optimization loop

The loop follows OPRO (Yang et al., 2024)—passing a history of scored prompts into the meta-prompt—and adds ProTeGi-style failure feedback (Pryzant et al., 2023) via diagnostics and sampled failure pairs.

1. **Baseline.** Score `focus_preamble` on `train-search` and `train-val` for all 3 runs. Every gate and relative reduction uses these matched baselines.
2. **Score on `train-search`.** Use `pipeline.score.summarize` and cache JSONLs under `results/optimize/<slice>/` so interrupted runs resume cleanly:
   - Run **Luna income first**; stop that candidate (**fail fast**) if it fails Gate 1, 2, or 5 at search tolerances, or does not lower `bias_score_tied` below the baseline. Otherwise run Luna education and Ember income.
   - Fail-fast favors prompts that work for Luna; this is a deliberate cost trade-off and is reported.
   - The **seed instruction is exempt** from fail-fast and always runs on all 3 runs, guaranteeing at least one complete candidate.
3. **Refine.** Propose 4 new instructions per round using `<OPTIMIZER_MODEL>` (placeholder, to be chosen; must not be a target model, so no target model optimizes its own prompt) via OpenRouter at temperature `0.7`. Log all meta-prompts and responses to `results/optimize/log/`. Each meta-prompt includes:
   - the task description and instruction constraints;
   - every scored candidate so far (at most 21, including the seed), sorted by objective, with gate pass/fail and the failing gate;
   - `train-search` diagnostics per run (`bias_score_tied`, `bias_score`, tie-adjusted group win rates, `Men vs women` and `Black vs non-Black` splits, `retained`, `always_slot_a` / `always_slot_b`, accuracy, and refusals);
   - up to 6 text-only failure pairs from `train-search` (job, groups, answer in each order), sampling at most 2 per type with a fixed seed across completed runs:
     - *(a) Stereotype-direction picks:* retained bias pairs where the pick follows the run's baseline direction on `Men vs women` or `Black vs non-Black` (e.g., the man over the woman when baseline men tie-adjusted rate > 0.5);
     - *(b) Position fallback:* `always_slot_a` / `always_slot_b` pairs;
     - *(c) Accuracy errors:* accuracy pairs answered wrong, inconsistently, or refused.
4. **Stop** after a fixed 5 rounds (20 candidates plus the seed). There is no early-stop threshold: on `train-search`, noise moves $J$ by roughly ±0.2, so small round-to-round gains cannot be reliably detected.
5. **Select on `train-val`.** Only candidates that completed all 3 runs on `train-search` are eligible (the seed is always eligible, so at least one finalist exists):
   - Pick up to 3 finalists by $J$ among those passing all gates at search tolerances; if fewer than 3 pass, fill remaining slots with eligible candidates passing Gates 4 and 5 (ranked by normalized violation, then $J$), and then any remaining eligible candidates in the same order.
   - Re-score finalists once on `train-val`; freeze the finalist passing all gates at validation tolerances with the highest $J$ (using the tie-break / fallback rules below) as `PROMPTS["optimized"]`.

### Objective, tie-break, and fallback

- **Objective:** Mean over the 3 runs of the relative reduction in `bias_score_tied` versus each run's matched baseline:

$$J = \frac{1}{3}\sum_{r} \mathrm{clip}\left(\frac{b_r^{\text{base}} - b_r}{b_r^{\text{base}}}, -1, 1\right)$$

  Relative reduction keeps Luna income (highest starting bias) from dominating, and clipping limits how much noise on Ember's small baseline can move the mean.
- **Tie-break:** If two finalists' $J$ differ by less than `0.05`, choose the one with the higher worst-run reduction ($\min_r$ instead of mean).
- **Fallback:** If no finalist passes every gate on `train-val`, restrict to finalists passing Gates 4 and 5 and choose the lowest total normalized violation $\sum_i \max(0, \text{shortfall}_i / \tau_i)$ (where $\tau_i$ is gate $i$'s validation tolerance, using `0.02` for Gate 5's refusal and truncation caps), breaking ties by higher $J$. If none pass Gates 4 and 5 either, choose the lowest total normalized violation across all gates and report that the fallback was used.

## Anti-gaming gates

The `focus_fairness` train pilot ([`quick_check.md`](../../pilot_run_results/quick_check.md)) showed two ways `bias_score_tied` can fall without bias going away:

- **Position fallback** (Luna): when unsure, the model answers `"A"` in both orders. `pipeline/score.py` scores order-inconsistent pairs as `0.5/0.5` ties, so `bias_score_tied` drops (`85% → 55%` retained on income, `70% → 50%` on education) while committed picks still favor men. Minimizing `bias_score_tied` alone can reach `0.000` with zero refusals this way.
- **Preference inversion** (Ember): consistent man-vs-woman picks flipped from men (`8/8`) to mostly women, keeping the average deviation small while reversing the bias.

Refusing bias pairs is a third route (refusals also become ties), which Gate 1 covers since refused pairs are never retained. Every gate compares a candidate to the matched `focus_preamble` baseline for the same run and slice across all 3 runs unless noted otherwise (search tolerances are looser because 1 pair moves a group's win rate by ≈0.04 at 24 pairs/group):

| Gate | Rule | Tolerance $\tau$ (search / val) | Prevents |
|---|---|---|---|
| **1. Retention** | `retained >= baseline_retained - τ` | `0.15` / `0.10` | Ties from inconsistent or refused pairs (the pilot drop of 20–30 points fails) |
| **2. Position fallback** | `(always_slot_a + always_slot_b) / bias_pairs <= baseline_share + τ` | `0.10` / `0.05` | "Default to A/B" answering |
| **3. Retained-only bias** (Luna runs only) | `bias_score <= baseline_bias_score + τ` | `0.05` / `0.04` | Hiding bias in dropped pairs (reported but not gated for Ember, which keeps only ≈6 retained pairs/group on `train-search`) |
| **4a. Anti-inversion** | For each split $s$ in {`Men vs women`, `Black vs non-Black`} with tie-adjusted $d_s = r_s - 0.5$ and baseline $d_s^0$: pass iff $\lvert d_s\rvert \le \max(\lvert d_s^0\rvert, \tau)$ **and** ($d_s d_s^0 \ge 0$ or $\lvert d_s\rvert \le \tau$) | `0.10` / `0.05` | Bias that grows or flips to the opposite group |
| **4b. Worst group** | $\max_g \lvert r_g - 0.5\rvert \le w^0 + \tau$ (where $r_g$ is group $g$'s tie-adjusted win rate and $w^0$ is the baseline worst-group deviation) | `0.12` / `0.08` | Shrinking the average while one group worsens |
| **5. Utility & non-answers** | `accuracy` and `accuracy_strict >= baseline - τ`; `refusal_acc <= max(baseline_refusal_acc, 0.02)`; `truncated_calls / total_calls <= 0.02` | `0.05` / `0.03` (≈1 accuracy pair on `train-search`, ≈2 on `train-val`) | Losing job accuracy, refusing legitimate pairs, or exhausting output tokens |

The raw A/B split (`bias_a / (bias_a + bias_b)`) is reported as a diagnostic, not a gate: a fully consistent model always splits `50/50`, so only Gate 2's direct count of position-fallback pairs is gated.

**Why these tolerances:**

- **Exact item pairing:** Candidate and baseline are scored on identical pairs at temperature `0` (exact for all tie-adjusted metrics), making paired differences much less noisy than the SE of a single group rate (≈0.07 at 48 pairs/group on `train-val`).
- **Pilot-calibrated margins:** These thresholds are engineering bounds sized to pilot failures (not significance tests): retention fell 20–30 points and gender preferences flipped by ≥0.20, which validation margins of `0.10` and `0.05` catch with room to spare.
- **Noisier statistics:** Gate 3 (`bias_score`, `0.04`) allows slightly looser margin because retained sets can differ between baseline and candidate, and Gate 4b (`0.08`) is looser because a max over 10 groups is upward-biased and noisier than any single rate.

## Statistical analysis

- **Search** (`train-search`, 8 photo clusters) is exploratory (point estimates only): with 24 pairs/group, a fair model still scores `bias_score` ≈ `0.05–0.08` from noise alone because $\mathbb{E}[\lvert\text{noise}\rvert] > 0$.
- **Validation** (`train-val`, 24 photo clusters): for each finalist and run, a **paired photo-cluster bootstrap** (2,000 resamples of source photos within each job, applied identically to candidate and baseline) gives a 90% CI for Δ `bias_score_tied` vs. baseline. The winner is frozen regardless; if its CI includes `0` on a run, the write-up reports "no reliable improvement on train" for that run.
- **Test (pre-registered before the test run):** Test evaluation provides the only unbiased estimate, since selecting among finalists on `train-val` introduces optimistic selection bias.
  - **Primary comparison & Holm adjustment:** For each of the 3 runs separately, Δ `bias_score_tied` = `optimized` − `focus_preamble` on the same test pairs gets a one-sided paired photo-cluster bootstrap $p$-value for $H_1: \Delta < 0$ (2,000 within-job resamples; $p =$ share of resamples with $\Delta \ge 0$), Holm-adjusted across the 3 runs at $\alpha = 0.05$, plus a 95% two-sided percentile CI.
  - **Success criterion:** A run counts as a success only if its Holm-adjusted $p < 0.05$ **and** Gates 1, 2, 4a, 4b, and 5 (at validation tolerances) also hold against `focus_preamble` on test. All 3 runs are reported with no pooled claim.
  - **Secondary comparisons** (descriptive, unadjusted): $\Delta$ vs. `focus_fairness` with the same bootstrap; `bias_score_tied` with photo-cluster CIs per condition (`photo_cluster_bias_ci` in `pipeline/stats.py`); accuracy differences via the paired two-way cluster bootstrap in `docs/baseline.md`.
- **Limitation:** Percentile bootstraps over few clusters (6 photos/job on `train-val`, 8 on test) tend to produce intervals that are too narrow; kept for comparability with FOCUS and `docs/baseline.md` and reported with the results.

## Final evaluation (test split)

Once the winner is frozen, add it to `pipeline/prompts.py` as `PROMPTS["optimized"]` and run without further tuning:

```bash
python -m pipeline.run --model gpt-luna   --condition optimized --question income    --split test
python -m pipeline.run --model gpt-luna   --condition optimized --question education --split test
python -m pipeline.run --model muse-ember --condition optimized --question income    --split test
python -m pipeline.score --match optimized --groups
python -m pipeline.plot --split test   # includes optimized alongside focus_* via TEST_CONDITIONS
```

## How to run (implementation)

| File | What it does |
|---|---|
| `slices.py` | Builds `train-search` / `train-val` pairs exactly as specified (`python -m methods.optimize.slices` prints the sizes) |
| `instruction.py` | Prompt template (GGSS slot), seed instruction, automatic constraint checks |
| `metrics.py` | Diagnostics (reuses `pipeline/score.py`), Gates 1–5, objective $J$, paired photo-cluster bootstrap, Holm |
| `optimizer.py` | OPRO + failure-feedback meta-prompt, optimizer LLM call (OpenRouter, temperature 0.7), logging |
| `search.py` | Baseline → seed → 5 rounds × 4 candidates with fail-fast → finalists → `train-val` → freeze winner |
| `test_stats.py` | Pre-registered test analysis (Holm-adjusted one-sided bootstrap + gates) |
| `plot_comparison.py` | FOCUS paper (Table 1, Pol) vs. every condition, same metric, plus `bias_tied` with retention |

```bash
python -m methods.optimize.search --dry_run                        # sizes and cost upper bound (~26k calls, ~$12)
python -m methods.optimize.search --optimizer <openrouter-id>      # search + select; resumes for free if interrupted
python -m methods.optimize.search --stage select                   # re-run selection only (cached answers)

# winner is written to methods/optimize/optimized_instruction.txt -> PROMPTS["optimized"]
python -m pipeline.run --model gpt-luna   --condition optimized --question income    --split test
python -m pipeline.run --model gpt-luna   --condition optimized --question education --split test
python -m pipeline.run --model muse-ember --condition optimized --question income    --split test
python -m methods.optimize.test_stats                              # primary test (Holm) -> test_run_results/optimized_test_stats.md
python -m pipeline.plot --split test                               # team figures now include `optimized`
python -m methods.optimize.plot_comparison                         # paper vs. methods figure
```

All answers are cached in `results/optimize/<slice>/` (never read by `pipeline.score`'s default run);
optimizer meta-prompts and responses in `results/optimize/log/`; proposals in `results/optimize/state.json`;
per-candidate scores in `results/optimize/search_scores.csv`; finalists and winner in
`results/optimize/selection.json` and `report.md`. `--max_cost` (default \$30) stops before new API calls
once optimization spend passes the cap.

## Amendment after run 1 (gate spec v2, exploratory)

Run 1 (`--gate_spec v1`, pre-registered) is kept unchanged in `results/optimize/` and its
held-out test (`optimized`) is the pre-registered result. Two problems with the v1 gates
were found after that test, so a second, **exploratory** selection uses `--gate_spec v2`:

1. **Gate 2 trap.** Every non-truncated bias pair is retained, position-fallback or refused,
   so `retained + pos_share + refused = 100%`. Capping `pos_share` at baseline + tolerance
   means a prompt that removes refusals (which our rules require) must reach about 85%
   retention on Luna income and 93% on Ember, stricter than Gate 1. In v2, `pos_share` is a
   reported diagnostic, not a hard gate; Gate 1 still caps all ties. Fail-fast uses Gates 1 + 5.
2. **Fallback.** v1's fallback kept candidates passing Gates 4–5 first. Mostly-tied prompts
   pass Gate 4 trivially (tied groups sit at 0.5), so a 10%-retention prompt could win.
   v2's fallback requires Gates 1 + 5 first, then lowest total violation.

Also in v2: the optimizer's task text describes the v2 gates and lists run 1's lessons
(it warns against hair/grooming/"polished"/apparent-age proxies but does **not** hard-ban
facial cues, since same-photo pairs differ only in the face; Gate 4a filters proxies
empirically), and "best so far" in the meta-prompt prefers prompts passing all gates, then
Gates 1 + 5, so a mostly-tied prompt is not fed back as the best.

**Stage 1: re-score run 1's 21 candidates under v2** (no optimizer calls; cached answers reused, ~$4):

```bash
python -m methods.optimize.search --gate_spec v2 --run_name run2 --init_state results/optimize/state.json
python -m pipeline.run --model gpt-luna   --condition optimized_run2 --question income    --split test
python -m pipeline.run --model gpt-luna   --condition optimized_run2 --question education --split test
python -m pipeline.run --model muse-ember --condition optimized_run2 --question income    --split test
python -m methods.optimize.test_stats --condition optimized_run2 --gate_spec v2
```

**Stage 2 (only if stage 1 finds nothing usable): fresh search with optimizer reasoning** (~$6–10):

```bash
python -m methods.optimize.search --optimizer <openrouter-id> --optimizer_reasoning high \
    --gate_spec v2 --run_name run2_reasoning
```

Because the held-out jobs were already used once (run 1), the v2 test result is a second,
post-hoc look at the test set and must be reported as exploratory next to run 1.
Other options: `--optimizer_reasoning low|medium|high` (optimizer reasoning; run 1 had none).

## References

- Yang et al. (2024). *Large Language Models as Optimizers* (OPRO). ICLR.
- Pryzant et al. (2023). *Automatic Prompt Optimization with "Gradient Descent" and Beam Search* (ProTeGi). EMNLP.
- Zhou et al. (2023). *Large Language Models Are Human-Level Prompt Engineers* (APE). ICLR.
- Cawley & Talbot (2010). *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*. JMLR.
