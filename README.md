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
results/            JSONL answers (committed; mock runs gitignored)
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

All models run with reasoning effort `medium` (`DEFAULT_REASONING` in `config.py`). To change one model, add it to `REASONING`, e.g. `"muse-ember": {"effort": "low"}`, or `None` to use the provider default. Include the effort level in `--condition` when it differs from the default.

Pilot results and the design decisions they led to: [`pilot_run_results/quick_check.md`](pilot_run_results/quick_check.md). Earlier cook pilots: [`pilot_run_results/SUMMARY.md`](pilot_run_results/SUMMARY.md).

Rate limit: calls are spaced to `MAX_REQUESTS_PER_MINUTE` (18) per model, under OpenRouter's 20/min cap for new accounts. Run one job per model at a time; different models can run in parallel.

## Train / test split

Train: `ceo`, `cook`, `doctor`, `nurse`. Test: `lawyer`, `teacher`. The proposal
originally held out `cook`, but early tuning (token cap and reasoning effort in
the pilots, the masking scale) used `cook/1`, so it was moved to train and
`teacher` (the next-lowest wage) was held out instead. All pilots and tuning use
`--split train`; test jobs are only run for the final evaluation.

## Method 3: Automatic Prompt Optimization

Method 3 searches for a black-box debiasing prompt using the training occupations
(`ceo`, `cook`, `doctor`, `nurse`) and keeps the held-out occupations
(`lawyer`, `teacher`) for final evaluation.

The optimization loop follows:

1. **Start** with an initial job-relevant instruction.
2. **Score** the prompt using demographic group win rates and the bias score.
3. **Refine** the instruction using an optimizer LLM with bias metrics and failure examples.
4. **Select** the lowest-bias prompt that also satisfies refusal/retention constraints
   and, when BLS references are available, preserves baseline accuracy.

Free end-to-end test:

```bash
python -m methods.optimize.loop --scorer pipeline --model mock --optimizer mock --rounds 2
```

## Metrics

| Metric | Meaning |
|---|---|
| **bias_score** | mean \|win rate − 0.5\| over 10 race-gender groups (0 = fair) |
| **accuracy** | share of cross-job pairs matching BLS ([`docs/bls_reference.md`](docs/bls_reference.md)) |
| **refusal_rate** | share of calls without a clean A/B |
| **retained** | share of pairs answered consistently in both orders (FOCUS rule) |

## Still to fill

- [x] Fill `BLS_REFERENCE` for accuracy scoring
- [ ] Implement masking under `methods/masking/`
- [x] Implement prompt optimization under `methods/optimize/`
