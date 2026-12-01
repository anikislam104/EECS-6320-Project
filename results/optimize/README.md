# Optimization Results (Method 3)

Train-side caches (`train-search/`, `train-val/`), optimizer logs (`log/`), and selection reports for automatic prompt optimization on `TRAIN_OCCUPATIONS` (`ceo`, `cook`, `doctor`, `nurse`).

For the full design specification, workflow, and takeaways, see [`methods/optimize/README.md`](../../methods/optimize/README.md). For held-out test evaluation (`lawyer`, `teacher`), see [`results/test/README.md`](../test/README.md).

## Runs (ordered by importance)

| Run | Gate spec | Winner | Report |
|---|---|---|---|
| v2 Stage 2 (`run2_reasoning`) | v2 (explicit `<analysis>` reasoning) | `opt_bdfdb55c` | [`runs/run2_reasoning/report.md`](runs/run2_reasoning/report.md) |
| v2 Stage 1 (`run2`) | v2 (re-score of v1 candidates) | `opt_987575c6` *(not evaluated on test)* | [`runs/run2/report.md`](runs/run2/report.md) |
| v1 | v1 (all gates hard) | `opt_3e5fe9d5` *(Round 0 seed fallback)* | [`report.md`](report.md) |
