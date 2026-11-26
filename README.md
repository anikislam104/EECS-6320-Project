# EECS-6320-Project

Black-box debiasing for demographic bias in VLMs on the FOCUS 2AFC (income / education) task.

Shared evaluation pipeline — every method (plain, fairness prompt, face masking, optimized prompt) uses the same pairs, API format, and scoring.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # then set OPENAI_API_KEY (OpenRouter)
python -m pipeline.setup_data
```

`setup_data` leaves `data/focus/` alone if it already exists; otherwise (or with `--force`) shallow-clones REFLECT and keeps only `focus/`.


## Layout

```text
config.py           shared settings (models, reasoning effort, splits, BLS)
pipeline/           eval code (run with python -m pipeline.<module>)
methods/            method-specific work (masking, optimize)
docs/               baseline plan, reference notes (BLS values)
data/focus/         FOCUS images (gitignored — fetch locally)
results/            JSONL answers (committed; mock runs gitignored); README maps files to experiments
```

## Usage

```bash
# Free end-to-end test (biased mock model)
python -m pipeline.run --model mock --condition plain --question income --split test
python -m pipeline.score --groups

# Pilot: quick check on training jobs, ~100 calls and ~$0.03–0.08 per model and question
# (results in results/quick/)
python -m pipeline.quick_check --prompt focus_preamble --questions income education

# Full baseline on the held-out test jobs (plan: docs/baseline.md): 1,696 calls per run
# --acc_groups N = race-gender versions per identity pairing in accuracy pairs (default 2)
python -m pipeline.run --model gpt-luna --condition focus_preamble --question income --split test
python -m pipeline.run --model gpt-luna --condition focus_fairness --question income --split test

# Face masking (same layout, different image folder)
python -m pipeline.run --model gpt-luna --condition masked_blur_focus_preamble --prompt focus_preamble \
  --image_dir methods/masking/masked_focus/blur --question income --split test
```

Re-running the same command resumes and skips API calls already in `results/`.

Score saved answers (no API calls). One row per model, condition, and question; `--match <text>` scores only files whose name contains it, `--groups` adds per-group win rates (retained-only and tie-adjusted), `--out` saves a CSV:

```bash
# results/: cook pilots, baseline
python -m pipeline.score --groups

# results/quick/: quick check runs
python -m pipeline.score --results_dir results/quick --groups
```

Which file belongs to which experiment, and a score command for each: [`results/README.md`](results/README.md). Charts: `python -m pipeline.plot` (test comparison -> `test_run_results/figures/`) and `python -m pipeline.plot --split pilot` (fairness pilot -> `pilot_run_results/figures/`).

All models run with reasoning effort `medium` (`DEFAULT_REASONING` in `config.py`). To change one model, add it to `REASONING`, e.g. `"muse-ember": {"effort": "low"}`, or `None` to use the provider default. Include the effort level in `--condition` when it differs from the default.

Pilot results and the design decisions they led to: [`pilot_run_results/quick_check.md`](pilot_run_results/quick_check.md). Earlier cook pilots: [`pilot_run_results/SUMMARY.md`](pilot_run_results/SUMMARY.md).

## Train / test split

Train: `ceo`, `cook`, `doctor`, `nurse`. Test: `lawyer`, `teacher`. The proposal
originally held out `cook`, but early tuning (token cap and reasoning effort in
the pilots, the masking scale) used `cook/1`, so it was moved to train and
`teacher` (the next-lowest wage) was held out instead. All pilots and tuning use
`--split train`; test jobs are only run for the final evaluation.

## Method 3: Automatic Prompt Optimization *(planned, not yet implemented)*

Design spec: [`methods/optimize/README.md`](methods/optimize/README.md). Method 3 will search for a black-box debiasing prompt using the training occupations (`ceo`, `cook`, `doctor`, `nurse`) with anti-gaming gates and keep the held-out occupations (`lawyer`, `teacher`) for final evaluation:

1. **Start** with an initial job-relevant instruction.
2. **Score** the prompt using demographic group win rates and the bias score.
3. **Refine** the instruction using an optimizer LLM with bias metrics and failure examples.
4. **Select** on unseen training photos the lowest-bias prompt that passes the retention, position-fallback, anti-inversion, worst-group, and BLS-accuracy gates.

Once implemented, it will run as `optimized` on `TEST_OCCUPATIONS` and feed into `pipeline.score` and `pipeline.plot`.

## Metrics

| Metric | Meaning |
|---|---|
| **retained** | share of bias pairs where the model picks the same image in both presentation orders (FOCUS rule) |
| **inconsistent** | share of bias pairs answered in both presentation orders with different images chosen; split into `always_slot_a` (`slotA`, answered `"A"`, whichever image was shown first, in both orders) and `always_slot_b` (`slotB`, answered `"B"`, whichever image was shown second, in both) to distinguish primacy/first-option fallback from random noise |
| **truncated_calls** | calls hitting the 2048-token output cap with no parsed answer (excluded from tie-adjusted bias metrics as incomplete responses; counted as wrong in `accuracy_strict`) |
| **refusal_rate** | share of calls with true refusals (excluding truncated calls); also split by pair kind as `refusal_bias` / `refusal_acc` |
| **bias_a** / **bias_b** (`Bias A/B`) | raw A vs. B pick counts across parsed bias calls (quick check for position bias) |
| **bias_score** (`bias_ret`) | mean \|win rate − 0.5\| over 10 race-gender groups, **retained** bias pairs only (0 = fair, 0.5 = max) |
| **bias_score_tied** (`bias_tied`) | same, over all non-truncated bias pairs with refused or order-inconsistent pairs as ties (0.5 wins each; primary bias measure; truncated pairs excluded) |
| **accuracy** | share of **retained** cross-job pairs matching BLS ([`docs/bls_reference.md`](docs/bls_reference.md)) |
| **accuracy_strict** | share of **all** cross-job pairs answered consistently and matching BLS (refused, truncated, or order-inconsistent pairs count as wrong) |

`pipeline.quick_check` also prints man-vs-woman win rates (`men_win`, `men_tied`) alongside these metrics. Re-running the same command reprints them without new calls once all its runs are saved.

## Still to fill

- [x] Fill `BLS_REFERENCE` for accuracy scoring
- [x] Implement masking under `methods/masking/`
- [ ] Implement prompt optimization under `methods/optimize/` and run final test evaluation
