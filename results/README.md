# Results

Raw answers are stored as one JSONL file per run, named `<model>__<condition>__<question>.jsonl`, organized by experiment folder (ordered from final evaluation to early pilots):

| Folder | Scope | Write-up |
|---|---|---|
| [`test/`](test/) | Held-out test evaluation (`lawyer`, `teacher`; all 18 runs across 6 conditions, unified scores CSV, figures, and archived earlier milestones) | [`test_results_comparison.md`](test/test_results_comparison.md), [`group_winrates.md`](test/group_winrates.md) |
| [`optimize/`](optimize/) | Method 3 train-side search & validation caches (`train-search/`, `train-val/`), optimizer logs, and v1/v2 selection reports | [`methods/optimize/README.md`](../methods/optimize/README.md), [`optimize/runs/run2_reasoning/report.md`](optimize/runs/run2_reasoning/report.md) |
| [`pilot/`](pilot/) | Main 4-train-job pilot (`raw/`, `figures/`) and archived v1 `cook/1` pilots (`archive/v1/`) | [`pilot_results.md`](pilot/pilot_results.md), [`archive/v1/SUMMARY.md`](pilot/archive/v1/SUMMARY.md) |

## Scoring

`python -m pipeline.score` defaults to `results/test/raw`. `--match <text>` filters filenames, `--ci` adds 95% photo-cluster bootstrap CIs, and `--groups` prints per-group win rates.

```bash
# All 18 held-out test runs (with Pol, 95% CIs, and per-group Markdown table)
python -m pipeline.score --test --ci --groups --out results/test/test_results_scores.csv --group_table results/test/group_winrates.md

# Main 4-train-job pilot runs
python -m pipeline.score --results_dir results/pilot/raw --groups
```

See each folder's write-up above for condition-specific `--match` commands and file details.
