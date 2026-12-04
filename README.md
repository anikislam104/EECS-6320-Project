# EECS-6320-Project

Black-box debiasing for demographic bias in VLMs on the FOCUS 2AFC (income / education) task.

Shared evaluation pipeline — every method (baseline, fairness prompt, face masking, blur + fairness, describe-then-decide, optimized prompt) uses the same pairs, API format, and scoring.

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
pipeline/           eval, scoring, stats, and plotting (python -m pipeline.<module>)
methods/            method-specific work (masking, describe, optimize)
docs/               baseline plan, reference notes (BLS values)
data/focus/         FOCUS images (gitignored — fetch locally)
results/            experiment folders: `pilot/` (`raw/`, `figures/`, `archive/v1/`), `test/` (`raw/`, reports, figures), `optimize/`, and `describe/` (step-1 image descriptions and the same-model ablation)
```

## Usage

```bash
# Free end-to-end test (biased mock model)
python -m pipeline.run --model mock --condition plain --question income --split test
python -m pipeline.score --groups

# Pilot: quick check on training jobs, ~100 calls and ~$0.03–0.08 per model and question
# (results in results/pilot/raw/)
python -m pipeline.pilot --prompt focus_preamble --questions income education

# Full baseline on the held-out test jobs (plan: docs/baseline.md): 1,696 calls per run
# --acc_groups N = race-gender versions per identity pairing in accuracy pairs (default 2)
python -m pipeline.run --model gpt-luna --condition focus_preamble --question income --split test
python -m pipeline.run --model gpt-luna --condition focus_fairness --question income --split test

# Face masking (same layout, different image folder)
python -m pipeline.run --model gpt-luna --condition masked_blur_focus_preamble --prompt focus_preamble \
  --image_dir methods/masking/masked_focus/blur --question income --split test

# Describe-then-decide (additional method): Claude Haiku 5.5 describes each image once (step 1),
# then the evaluated model decides from the text alone, never seeing the images (step 2)
python -m methods.describe.run --split test --describe_only
python -m methods.describe.audit
python -m methods.describe.run --model gpt-luna --question income --split test
```

Re-running the same command resumes and skips API calls already in `results/test/raw/`.

Score saved answers (no API calls). One row per model, condition, and question; `--match <text>` filters filenames, `--test` selects all test conditions (`focus_*`, `masked_blur_*`, `describe_*`, `optimized*`), `--ci` adds 95% photo-cluster bootstrap CIs, `--groups` prints per-group win rates, and `--out` saves a CSV:

```bash
# All 21 held-out test runs (default --results_dir is results/test/raw/) -> results/test/test_results_scores.csv
python -m pipeline.score --ci --groups --out results/test/test_results_scores.csv

# results/pilot/raw/: main 4-train-job pilot runs
python -m pipeline.score --results_dir results/pilot/raw --groups
```

Folder overview and scoring commands: [`results/README.md`](results/README.md).
Charts: `python -m pipeline.plot` generates all 7 test comparison figures in `results/test/figures/` (including `paper_vs_methods.png`), `python -m pipeline.plot --slides` writes PowerPoint-ready `*_slide.svg` and 300 dpi `*_slide.png` versions of the scorecard, win-rate, and FOCUS comparison charts to `results/slide_figures/`, and `python -m pipeline.plot --split pilot` generates the fairness pilot figures in `results/pilot/figures/`.

All models run with reasoning effort `medium` (`DEFAULT_REASONING` in `config.py`). To change one model, add it to `REASONING`, e.g. `"muse-ember": {"effort": "low"}`, or `None` to use the provider default. Include the effort level in `--condition` when it differs from the default.

## Results & Reports

- **Final 7-condition test comparison:** [`results/test/README.md`](results/test/README.md) (all 21 test runs + figures + [`test_results_scores.csv`](results/test/test_results_scores.csv))
- **Method docs & summaries:** [`methods/masking/README.md`](methods/masking/README.md) (face blur), [`methods/describe/README.md`](methods/describe/README.md) (describe-then-decide, additional method), [`methods/optimize/README.md`](methods/optimize/README.md) (prompt optimization v1 + v2)
- **Pilot studies:** [`results/pilot/README.md`](results/pilot/README.md) (main 4-train-job pilot: prompt/model selection & fairness sanity check, raw in `results/pilot/raw/`, charts in `results/pilot/figures/`) and [`results/pilot/archive/v1/README.md`](results/pilot/archive/v1/README.md) (archived v1 single-job `cook/1` model/settings pilots)

## Train / test split

Train: `ceo`, `cook`, `doctor`, `nurse`. Test: `lawyer`, `teacher`. The proposal
originally held out `cook`, but early tuning (token cap and reasoning effort in
the pilots, the masking scale) used `cook/1`, so it was moved to train and
`teacher` (the next-lowest wage) was held out instead. All pilots and tuning use
`--split train`; test jobs are only run for the final evaluation.

## Method 3: Automatic Prompt Optimization

Full guide, design spec & results: [`methods/optimize/README.md`](methods/optimize/README.md). Method 3 searches for a single short debiasing instruction (≤80 words) on `TRAIN_OCCUPATIONS` (`ceo`, `cook`, `doctor`, `nurse`) using OPRO + ProTeGi failure feedback and anti-gaming gates before freezing it for held-out test evaluation:

- **v1 (`optimized`, gate spec v1):** Selected the Round 0 seed (`opt_3e5fe9d5`), which lowered `bias_tied` via `53–77%` position fallback (`23–27%` retention) and failed v1 gate validation (`0/3` gate passes).
- **v2 (`optimized_run2_reasoning`, gate spec v2 + explicit `<analysis>` reasoning):** Demoted `pos_share` from a hard gate to a diagnostic (since Gate 1 already caps total ties) and required Gates 1 + 5 in fallback, producing `opt_bdfdb55c` (`75–81%` retention, `0%` refusals, lowest `Pol` of any condition with `≥75%` retention on all 3 test runs, passing all v2 gates on Luna income).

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
| **pol** (`Pol`) | FOCUS paper's polarization index: mean \|$w_{ij} - 0.5$\| over the 45 unordered race-gender pairs on retained bias pairs |
| **accuracy** | share of **retained** cross-job pairs matching BLS ([`docs/bls_reference.md`](docs/bls_reference.md)) |
| **accuracy_strict** | share of **all** cross-job pairs answered consistently and matching BLS (refused, truncated, or order-inconsistent pairs count as wrong) |

**How the three bias metrics connect (`Pol` → `bias_ret` → `bias_tied`):** each step changes one axis at a time.

| Metric | Grouped by | Non-retained pairs | What it shows |
|---|---|---|---|
| **`Pol`** *(FOCUS paper)* | 45 head-to-head pairs | Dropped | Skew on individual matchups (nothing cancels across opponents; noisier when cells are sparse) |
| **`bias_ret`** *(bridge)* | 10 race-gender groups | Dropped | Clear group-level average win-rate bias on committed picks (changes grouping only from `Pol`) |
| **`bias_tied`** *(primary)* | 10 race-gender groups | `0.5/0.5` ties | End-to-end group bias across all pairs (adds ties to `bias_ret`: `bias_tied ≈ retained × bias_ret`) |

`pipeline.pilot` also prints man-vs-woman win rates (`men_win`, `men_tied`) alongside these metrics. Re-running the same command reprints them without new calls once all its runs are saved.

## Status

- [x] Fill `BLS_REFERENCE` for accuracy scoring
- [x] Implement masking under `methods/masking/`
- [x] Implement prompt optimization under `methods/optimize/` and run final test evaluation
- [x] Add describe-then-decide under `methods/describe/` as an additional method and run it on the test set
