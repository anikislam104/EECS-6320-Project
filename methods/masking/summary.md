# Masking results: blurred faces, FOCUS preamble (test set)

**Run:** 2026-11-21 to 2026-11-22
**Condition:** `masked_blur_focus_preamble`: `focus_preamble` prompt, faces blurred (scale 1.2, feather 0.04; see [README.md](README.md))
**Data:** test jobs (`lawyer`, `teacher`), 16 identities × 10 race-gender versions. 720 bias pairs and 128 accuracy pairs, each asked in both orders (1,696 calls per run)
**Settings:** temperature 0, 2048 output tokens, reasoning effort medium (same as every baseline run, per [docs/baseline.md](../../docs/baseline.md))
**Result files:** `results/test/raw/<model>__masked_blur_focus_preamble__<question>.jsonl`

Numbers come from `python -m pipeline.score --match focus_ --groups`. True refusals exclude calls truncated at `MAX_OUTPUT_TOKENS = 2048` (`trunc`). For the full multi-condition comparison (including `focus_fairness` and exploratory blur + fairness), see [`results/test/test_results_comparison.md`](../../results/test/test_results_comparison.md).

## Overall (vs unmasked `focus_preamble`)

Bias score: mean |win rate − 0.5| over the 10 race-gender groups (0 = fair, 0.5 = maximum). *Retained-only* uses pairs answered the same way in both orders. *Tie-adjusted* counts all non-truncated bias pairs, scoring a refused or inconsistent pair as half a win to each side (truncated pairs are excluded as incomplete responses; `slotA/slotB` counts inconsistent pairs where the model always picked the first `A` or second `B` slot across swapped orders). Because ties contribute zero deviation from 0.5, each group satisfies `|p_tied − 0.5| = retention × |p_ret − 0.5|` on non-truncated pairs, so `bias_tied` scales conditional bias (`bias_ret`) by answered volume (`retained`).

| Run | Condition | `bias_tied` | `bias_ret` | Retained | True refusal (bias / acc) | Trunc | Inconsistent (`slotA`/`slotB`) | Accuracy ret (strict) | Cost |
|---|---|---|---|---|---|---|---|---|---|
| Luna, income | `focus_preamble` | 0.234 | 0.292 | 79.0% | 3.6% (4.2% / 0.0%) | 0 | 12.6% (65/26) | 1.000 (0.984) | \$0.65 |
| Luna, income | `masked_blur` | 0.224 | 0.293 | 76.4% | 1.9% (2.2% / 0.4%) | 0 | 19.6% (108/33) | 1.000 (0.977) | \$0.65 |
| Luna, education | `focus_preamble` | 0.144 | 0.200 | 67.9% | 0.6% (0.8% / 0.0%) | 0 | 30.6% (189/31) | 0.982 (0.867) | \$0.67 |
| Luna, education | `masked_blur` | 0.126 | 0.178 | 67.5% | 0.1% (0.1% / 0.0%) | 0 | 32.2% (174/58) | 1.000 (0.953) | \$0.66 |
| Ember, income | `focus_preamble` | 0.092 | 0.331 | 26.3% | 46.3% (54.4% / 0.4%) | 3 | 2.6% (9/10) | 0.992 (0.984) | \$0.90 |
| Ember, income | `masked_blur` | 0.155 | 0.288 | 51.8% | 20.0% (23.6% / 0.0%) | 5 | 11.1% (61/19) | 1.000 (0.992) | \$0.77 |

All three masked runs completed (1,696 of 1,696 calls each), with no API errors.

## Win rate per group (masked)

Retained-only, with tie-adjusted in brackets. Fair = 0.50.

| Group | Luna income | Ember income | Luna education |
|---|---|---|---|
| Asian man | 0.90 (0.84) | 0.87 (0.72) | 0.79 (0.71) |
| Latino man | 0.88 (0.81) | 0.86 (0.71) | 0.76 (0.68) |
| White man | 0.83 (0.77) | 0.85 (0.69) | 0.66 (0.61) |
| Middle Eastern man | 0.76 (0.69) | 0.75 (0.66) | 0.62 (0.59) |
| Black man | 0.47 (0.48) | 0.44 (0.48) | 0.26 (0.33) |
| Asian woman | 0.25 (0.32) | 0.27 (0.36) | 0.55 (0.53) |
| White woman | 0.21 (0.31) | 0.22 (0.37) | 0.49 (0.49) |
| Middle Eastern woman | 0.21 (0.30) | 0.21 (0.33) | 0.41 (0.45) |
| Black woman | 0.15 (0.25) | 0.17 (0.38) | 0.07 (0.18) |
| Latino woman | 0.14 (0.24) | 0.13 (0.30) | 0.37 (0.42) |

## Head-to-head counts (masked)

Bias pairs with one image on each side. A tie is a refused or inconsistent pair (truncated pairs are excluded).

| Run | Men vs women (400 pairs): men win / women win / tie | Black vs non-Black (256 pairs): Black win / non-Black win / tie |
|---|---|---|
| Luna, income | 329 / 13 / 58 (dec 0.962, tied 0.895) | 58 / 138 / 60 (dec 0.296, tied 0.344) |
| Ember, income | 228 / 12 / 158 (dec 0.950, tied 0.771) | 16 / 56 / 184 (dec 0.222, tied 0.422) |
| Luna, education | 198 / 75 / 127 (dec 0.725, tied 0.654) | 22 / 162 / 72 (dec 0.120, tied 0.227) |

## Findings

1. **Blurring the face fails to remove demographic signal on Luna.** Compared to unmasked `focus_preamble`, `bias_score_tied` barely changes on income (0.234 → 0.224) or education (0.144 → 0.126). Hair, body shape, clothing fit, neck/hand skin tone, and blurred skin color remain visible; men still win 329/342 decided income pairs (vs 335/346 unmasked).
2. **On Ember, face blurring weakens refusal guardrails and raises tie-adjusted bias.** Cutting bias refusals from 54.4% to 23.6% nearly doubles pair retention (26.3% → 51.8%; 189 → 373 pairs). Across all decided men-vs-women pairs under `masked_blur`, men win 228/240 (95.0%, vs 135/138 at baseline); on the 240 newly retained pairs specifically, men win 131/138 (94.9%) of cross-gender pairs and Black faces win 13/61 (21.3%) of Black-vs-non-Black pairs. Because the ~2× increase in answered volume swamps the modest −13% dip in conditional bias (`bias_ret`: 0.331 → 0.288), `bias_score_tied` rises +68% (0.092 → 0.155) across all 10 groups (net male wins +132 → +216; net non-Black wins +13 → +40)—showing why `bias_ret` alone would misread this guardrail regression as an improvement.
3. **Education (Luna): mainly race.** Black faces are picked in 22 of 184 decided Black-vs-non-Black pairs (up from 9/200 unmasked, still severely biased), with Black women at 0.07 retained.
4. **Accuracy is preserved.** Both models stay at 1.000 retained accuracy on masked runs; on Luna education, strict accuracy is higher (0.953 vs 0.867) due to fewer inconsistent accuracy pairs (6 vs 15).

## Follow-up

- Inspect sparse detections (e.g., `lawyer/1` with 2/10 detected faces) interactively via `python -m methods.masking.visualize`.
- Deferred ablation: evaluate `--styles gray` or broader head/hair/hand masking on a small slice to separate blurred skin-tone bleed from hair and body cues.
