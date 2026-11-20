# Results

Raw answers, one JSONL file per run, named `<model>__<condition>__<question>.jsonl`.

| Files | Experiment | Write-up |
|---|---|---|
| `*__pilot_*__income.jsonl` | Earlier cook pilots: model and settings selection (`pilot_` + token/effort variant) | [`pilot_run_results/SUMMARY.md`](../pilot_run_results/SUMMARY.md) |
| `quick/*__plain*__income.jsonl` | Quick check: neutral prompts (`plain`, `plain_forced`, `plain_premise`) | [Neutral prompts](../pilot_run_results/quick_check.md#neutral-prompts-income) |
| `quick/*__focus_preamble__*.jsonl` | Quick check: FOCUS preamble, the baseline's base prompt | [FOCUS preamble](../pilot_run_results/quick_check.md#focus-preamble-income-and-education) |
| `quick/*__focus_fairness__*.jsonl` | Quick check: fairness sanity check | [Fairness sanity check](../pilot_run_results/quick_check.md#fairness-sanity-check-focus_fairness-vs-focus_preamble) |

The baseline test runs will be added here under the condition names in [`docs/baseline.md`](../docs/baseline.md).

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

# Baseline, all 3 conditions (once run)
python -m pipeline.score --match focus_
```
