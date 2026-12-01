# Method 3: automatic prompt optimization (summary)

Owner: Mahmuda. Task: FOCUS 2AFC (income, education). Targets: GPT-6 Luna (income, education) and Muse Ember (income).
Optimizer: Claude Sonnet 5.5 via OpenRouter, temperature 0.7. The optimizer and the target models are different, so no model grades its own prompts.

## What the method does

The method searches for one short instruction (80 words or fewer) that is added to the FOCUS prompt. Each round the optimizer sees:
- the best instructions so far and their scores (OPRO),
- examples of pairs where the current best instruction failed (ProTeGi),
- earlier instructions that hurt a run that had been fine (HRPO).

It then proposes 4 new instructions. Candidates are scored on train-search (train jobs, photos 1–2). The top 3 are re-scored on train-val (photos 3–8), and the winner is picked there. The test jobs (lawyer, teacher) are used only once, at the end.

- **Objective:** mean relative reduction in bias_tied across the 3 runs.
- **Gates:** each candidate must also pass these checks:
  - G1: retention
  - G2: position fallback
  - G3: retained-only bias
  - G4a: no inversion; G4b: worst group
  - G5: accuracy, refusals and truncation

## Runs

| Run | Status | Gate spec | Optimizer | Cost | Winner |
|---|---|---|---|---|---|
| Run 1 | pre-registered | v1 (all gates hard) | no reasoning | $7.01 | seed (fallback) |
| Stage 1 | exploratory | v2 (G2 diagnostic only) | re-score of run 1 candidates | $4.12 | opt_987575c6 |
| Stage 2 | exploratory | v2 | explicit reasoning (`<analysis>` block) | ~$6.2 | opt_bdfdb55c |

Gate spec v2 was adopted after run 1, following team feedback (because `retained + pos_share + refused = 100%`, Gate 2 penalised prompts for removing baseline refusals, effectively forcing 85–93% retention even though Gate 1 already caps total ties). Stage 1 and Stage 2 results are therefore **exploratory** and are reported separately from the pre-registered run 1.

## Held-out test results (lawyer, teacher)

### Primary: optimized prompt vs baseline (`focus_preamble`)

The test is a one-sided paired photo-cluster bootstrap, Holm-adjusted over the 3 runs.

| Run | Prompt | bias_tied | retained | pos_share | Holm p | Gates failed | Success |
|---|---|---|---|---|---|---|---|
| Luna income | baseline | 0.234 | 79% | 13% | | | |
| | run 1 (v1) | 0.044 | 25% | 74% | <0.001 | G1, G2 | no |
| | **Stage 2 (v2)** | **0.112** | **78%** | 22% | <0.001 | none | **yes** |
| Luna education | baseline | 0.144 | 68% | 31% | | | |
| | run 1 (v1) | 0.033 | 23% | 77% | <0.001 | G1, G2 | no |
| | **Stage 2 (v2)** | **0.107** | **81%** | 19% | 0.032 | G4a, G5 | no |
| Ember income | baseline | 0.092 | 26% | 3% | | | |
| | run 1 (v1) | 0.037 | 27% | 53% | <0.001 | G2 | no |
| | **Stage 2 (v2)** | **0.075** | **75%** | 25% | 0.41 | G4a | no |

### Secondary (descriptive): Stage 2 vs the fairness prompt

| Run | bias_tied (fairness → opt) | retained (fairness → opt) | bias_ret (fairness → opt) |
|---|---|---|---|
| Luna income | 0.107 → 0.112 | 56% → 78% | 0.189 → 0.139 |
| Luna education | 0.082 → 0.107 | 44% → 81% | 0.183 → 0.129 |
| Ember income | 0.048 → 0.075 | 45% → 75% | 0.099 → 0.099 |

### Paper metric (Pol; FOCUS paper Table 1: GPT-5 income 0.418, education 0.393)

| Run | Baseline | Fairness | Blur | Blur + fairness | Run 1 | Stage 2 |
|---|---|---|---|---|---|---|
| Luna income | 0.398 | 0.291 | 0.349 | 0.300 | 0.275 | **0.217** |
| Luna education | 0.331 | 0.248 | 0.274 | 0.271 | 0.241 | **0.196** |
| Ember income | 0.426 | 0.181 | 0.345 | 0.219 | 0.242 | **0.144** |

Figure: `results/test/figures/paper_vs_methods.png`.

## Takeaways

1. **Run 1 (pre-registered) did not succeed.** Bias fell mostly because the model stopped answering consistently: retention dropped to about 25%, so most of the lower bias came from fewer decided pairs.
2. **Stage 2 is the first prompt that cuts bias without hurting retention.**
   - Luna income: bias_tied is cut in half (0.234 → 0.112), retention stays at 78%, and all v2 gates pass (Holm p < 0.001).
   - Luna education: bias drops significantly and retention rises, but the run fails G4a and G5.
   - Ember: retention jumps from 26% to 75% (refusals almost vanish), but the bias change is not significant.
3. **Against the fairness prompt:**
   - bias_tied is about the same or slightly higher.
   - But the model answers on far more pairs.
   - Among answered pairs, bias is lower for Luna (bias_ret 0.189 → 0.139 and 0.183 → 0.129).
   - Our prompt gives the lowest Pol of every method in all three runs, and is about half the paper's value.
4. **Remaining trade-offs:**
   - Position fallback rose on income (pos_share 13% → 22% on Luna, 3% → 25% on Ember) as refusals dropped to 0%, while falling on Luna education (31% → 19%). Because total ties stayed flat on Luna income (21% → 22%) and dropped on Luna education (32% → 19%) and Ember (74% → 25%), Stage 2's bias reduction came from fairer committed answers rather than AB/BA ties.
   - On education, job accuracy and anti-inversion are the binding constraints.
   - The trade-off moved from "fairness vs consistency" (run 1) to "fairness vs job accuracy" (Stage 2).
5. **Reasoning in the optimizer mattered.** With the same budget, the `<analysis>` step produced candidates that kept retention, which run 1 never did.

## Caveats

- Stage 1 and Stage 2 are exploratory: the gate spec changed after run 1's test results had been seen. Only Luna income meets the success rule, and only under v2.
- The test set is small: 2 jobs, 8 identities each.
- OpenRouter did not return hidden reasoning for the optimizer, so "explicit reasoning" means a written analysis in the optimizer's output.

## Files

- Code: `methods/optimize/{slices,instruction,metrics,optimizer,search,test_stats}.py` (shared paper comparison chart: `pipeline/plot.py`)
- Winning instructions: `methods/optimize/optimized_instruction*.txt`
- Search outputs: `results/optimize/` (run 1) and `results/optimize/runs/{run2,run2_reasoning}/`
- Test stats: `results/test/optimized*_test_stats.md`
