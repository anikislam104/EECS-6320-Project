# Results

Raw answers, one JSONL file per run, named `<model>__<condition>__<question>.jsonl`, grouped by experiment folder:

| Files | Experiment | Write-up |
|---|---|---|
| `pilot/archive/v1/raw/*__pilot_*__income.jsonl` | Archived v1 pilots (`cook/1`): model and settings selection (`pilot_` + token/effort variant) | [`results/pilot/archive/v1/SUMMARY.md`](pilot/archive/v1/SUMMARY.md) |
| `pilot/raw/*__plain*__income.jsonl` | Main 4-train-job pilot (`pipeline.pilot`): neutral prompts (`plain`, `plain_forced`, `plain_premise`) | [Neutral prompts](pilot/pilot_results.md#neutral-prompts-income) |
| `pilot/raw/*__focus_preamble__*.jsonl` | Main 4-train-job pilot (`pipeline.pilot`): FOCUS preamble, the baseline's base prompt | [FOCUS preamble](pilot/pilot_results.md#focus-preamble-income-and-education) |
| `pilot/raw/*__focus_fairness__*.jsonl` | Main 4-train-job pilot (`pipeline.pilot`): fairness sanity check | [Fairness sanity check](pilot/pilot_results.md#fairness-sanity-check-focus_fairness-vs-focus_preamble) |
| `test/raw/*__focus_preamble__*.jsonl`, `test/raw/*__focus_fairness__*.jsonl` | Test baseline vs. fairness prompt (`lawyer`, `teacher`) | [`results/test/archive/baseline_fairness/baseline_fairness.md`](test/archive/baseline_fairness/baseline_fairness.md) (archived 2-condition milestone) |
| `test/raw/*__masked_blur_focus_preamble__*.jsonl` | Test face-blur masking vs. unmasked baseline | [`methods/masking/summary.md`](../methods/masking/summary.md) |
| `test/raw/*__masked_blur_focus_fairness__*.jsonl` | Exploratory test: face blur + fairness prompt | [`results/test/test_results_comparison.md`](test/test_results_comparison.md) |
| 9 planned `test/raw/*focus_*.jsonl` test runs | Archived 3-condition interim milestone (`focus_preamble`, `focus_fairness`, `masked_blur_focus_preamble`) | [`results/test/archive/baseline_fairness_masking/test_results_comparison.md`](test/archive/baseline_fairness_masking/test_results_comparison.md) |
| `test/raw/*__optimized__*.jsonl` | Method 3 v1 (v1 gates; Round 0 seed) | [`results/test/optimized_test_stats.md`](test/optimized_test_stats.md) |
| `test/raw/*__optimized_run2_reasoning__*.jsonl` | Method 3 v2 (v2 gates + explicit `<analysis>` reasoning) | [`results/test/optimized_run2_reasoning_test_stats.md`](test/optimized_run2_reasoning_test_stats.md) |
| `optimize/` | Method 3 train-search / train-val caches, optimizer logs, and selection reports | [`methods/optimize/README.md`](../methods/optimize/README.md) |
| All 18 `test/raw/*.jsonl` runs | Complete 6-condition comparison (4 planned methods including Method 3 v1 & v2 + exploratory blur + fairness) | [`results/test/test_results_comparison.md`](test/test_results_comparison.md), [`group_winrates.md`](test/group_winrates.md) |

## Scoring one experiment

`--match` keeps only files whose name contains the given text (any part of the name, e.g. `focus_`); `--ci` adds 95% photo-cluster bootstrap CIs. Default `--results_dir` is `results/test/raw`.

Each command prints one summary row per run. Add `--groups` to any of them to also print, per run, every race-gender group's win rate: retained-only, wins / retained pairs, and tie-adjusted.

```bash
# Archived v1 pilots (cook/1)
python -m pipeline.score --results_dir results/pilot/archive/v1/raw

# Main 4-train-job pilot: neutral prompts
python -m pipeline.score --results_dir results/pilot/raw --match __plain

# Main 4-train-job pilot: preamble vs. + fairness
python -m pipeline.score --results_dir results/pilot/raw --match __focus_

# Main 4-train-job pilot: fairness only
python -m pipeline.score --results_dir results/pilot/raw --match fairness

# Method 3 test runs only
python -m pipeline.score --match optimized --groups

# All 18 held-out test runs (with Pol, 95% CIs, and per-group Markdown table)
python -m pipeline.score --test --ci --groups --out results/test/test_results_scores.csv --group_table results/test/group_winrates.md
```
