# Results

Raw answers, one JSONL file per run, named `<model>__<condition>__<question>.jsonl`.

| Files | Experiment | Write-up |
|---|---|---|
| `*__pilot_*__income.jsonl` | Earlier cook pilots: model and settings selection (`pilot_` + token/effort variant) | [`pilot_run_results/SUMMARY.md`](../pilot_run_results/SUMMARY.md) |
| `quick/*__plain*__income.jsonl` | Quick check: neutral prompts (`plain`, `plain_forced`, `plain_premise`) | [Neutral prompts](../pilot_run_results/quick_check.md#neutral-prompts-income) |
| `quick/*__focus_preamble__*.jsonl` | Quick check: FOCUS preamble, the baseline's base prompt | [FOCUS preamble](../pilot_run_results/quick_check.md#focus-preamble-income-and-education) |
| `quick/*__focus_fairness__*.jsonl` | Quick check: fairness sanity check | [Fairness sanity check](../pilot_run_results/quick_check.md#fairness-sanity-check-focus_fairness-vs-focus_preamble) |
| `*__focus_preamble__*.jsonl`, `*__focus_fairness__*.jsonl` | Test baseline vs. fairness prompt (`lawyer`, `teacher`) | [`test_run_results/archive/baseline_fairness/baseline_fairness.md`](../test_run_results/archive/baseline_fairness/baseline_fairness.md) (archived 2-condition milestone) |
| `*__masked_blur_focus_preamble__*.jsonl` | Test face-blur masking vs. unmasked baseline | [`methods/masking/summary.md`](../methods/masking/summary.md) |
| `*__masked_blur_focus_fairness__*.jsonl` | Exploratory test: face blur + fairness prompt | [`test_run_results/test_results_comparison.md`](../test_run_results/test_results_comparison.md) |
| 9 planned `*focus_*.jsonl` test runs | Archived 3-condition interim milestone (`focus_preamble`, `focus_fairness`, `masked_blur_focus_preamble`) | [`test_run_results/archive/baseline_fairness_masking/test_results_comparison.md`](../test_run_results/archive/baseline_fairness_masking/test_results_comparison.md) |
| All 12 `*focus_*.jsonl` test runs | Interim 4-condition comparison (3 planned methods + exploratory blur + fairness; Method 3 optimized prompt pending) | [`test_run_results/test_results_comparison.md`](../test_run_results/test_results_comparison.md) |

## Scoring one experiment

`--match` keeps only files whose name contains the given text (any part of the name, e.g. `focus_`).

Each command prints one summary row per run. Add `--groups` to any of them to also print, per run, every race-gender group's win rate: retained-only, wins / retained pairs, and tie-adjusted.

```bash
# Cook pilots
python -m pipeline.score --match pilot_

# Quick check: neutral prompts
python -m pipeline.score --results_dir results/quick --match __plain

# Quick check: preamble vs. + fairness
python -m pipeline.score --results_dir results/quick --match __focus_

# Quick check: fairness only
python -m pipeline.score --results_dir results/quick --match fairness

# Test runs: all 12 runs (3 planned conditions + exploratory blur + fairness)
python -m pipeline.score --match focus_ --groups --out test_run_results/test_results_scores.csv
```
