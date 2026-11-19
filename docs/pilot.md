# Pilot plan (before the full baseline)

The new setup has not been run on a real model yet: the reworded prompts, the cross-job accuracy pairs, and the neutral `plain` prompt (no stereotype preamble) as the base for every condition. This pilot checks that it works, picks the models and the base prompt, and measures the inputs needed to size the test set. Training jobs only; test jobs (lawyer, teacher) are not touched until the final evaluation.

## Questions the pilot answers

1. **Does the pipeline work?** Accuracy pairs get clean A/B answers and the "two different people" wording doesn't confuse models.
2. **Which models are measurable?** Refusals, retention, and position bias under `plain`.
3. **Is `plain` a usable base?** Models still show measurable bias (headroom for debiasing), and accuracy is meaningful.
4. **Power inputs:** how much accuracy answers change across race-gender versions of the same identity pairing, and how often two conditions disagree.

## Setup

- **Models:** `gpt-luna`, `claude-haiku`, `muse-ember`. Llama 4 Scout (open-weight) and Gemini Flash-Lite (too expensive) are dropped.
- **Data:** `--split train --max_identities_per_job 2` (ceo, cook, doctor, nurse; identities 1–2).
- **Settings:** shared defaults (temperature 0, 2048 output tokens, reasoning effort medium); default `--acc_groups 2`.
- **Naming:** use `pilot2_<prompt>` conditions so results don't mix with the old cook pilots.

| Per model | Bias pairs | Accuracy pairs | Calls | Cost |
|---|---|---|---|---|
| Income | 360 | 48 (24 identity pairings × 2) | 816 | ~$0.35 |
| Education | 360 | 40 (20 × 2) | 800 | ~$0.35 |

Costs use the per-call rates recorded in [`pilot_run_results/SUMMARY.md`](../pilot_run_results/SUMMARY.md) ($0.035–0.041 per 90 calls). Muse Ember may cost more at medium effort because of its hidden reasoning tokens.

**Why 2 identities:** 1 identity per job is too thin (the cook pilots had only 1–9 retained pairs per group, and 4 source photos can't separate models). 3 identities would cost ~$0.55 per run for steadier numbers than a go/no-go decision needs.

## Stage 1: validate on one model (~$0.35)

```bash
python -m pipeline.run --model gpt-luna --condition pilot2_plain --prompt plain \
  --question income --split train --max_identities_per_job 2
python -m pipeline.score --groups
```

Read the raw outputs of the accuracy pairs, not just the scores.

- **Go:** accuracy pairs answer cleanly (refusal rate similar to bias pairs), accuracy is well above 50%, and bias pairs show the expected direction.
- **Stop and fix:** accuracy near 50% or refusals concentrated on accuracy pairs point to a prompt or pair problem.

## Stage 2: check the other models (~$1)

Same command for `claude-haiku` and `muse-ember`, plus one `--question education` run on `gpt-luna`.

Keep a model if:

- **Retention:** at least ~60% of bias pairs answered consistently in both orders.
- **Position bias:** A/B picks roughly balanced.
- **Bias headroom:** clear bias remains (cook pilots under the stereotype preamble scored 0.30–0.38).
- **Accuracy:** above ~70% on accuracy pairs.

If a model fails only on retention, run `--prompt focus_preamble` (the FOCUS stereotype preamble) for that model to see whether the preamble is what makes it answer. Switch the whole design to the preamble only if most models fail under `plain`; never mix base prompts across models. Claude runs `plain` only (it refused 100% under the preamble); if it still can't be measured, report its refusal rate as a finding.

## Stage 3: one debiasing condition (~$0.35)

The fairness condition (`plain` + the GGSS instruction) on the best model from Stage 2 (Luna shown), same data as Stage 1:

```bash
python -m pipeline.run --model gpt-luna --condition pilot2_fairness --prompt fairness \
  --question income --split train --max_identities_per_job 2
```

This:

- confirms the condition pipeline works before scaling,
- checks that the fairness line doesn't trigger a burst of refusals,
- measures how often two conditions disagree, the input that sets how many test pairs are needed.

## Scoring gaps

`pipeline/score.py` doesn't yet report the A/B pick split, refusals by pair kind (bias vs. accuracy), cross-version agreement, or condition disagreement. Compute these from the result JSONLs for the pilot; add them to `score.py` only if the full runs need them.

## Rules

- Train jobs only.
- The pilot chooses models and the base prompt, nothing else. Debiasing prompts are not tuned on pilot results.
- Record each run (model, prompt, settings, cost) in `pilot_run_results/`, as with the cook pilots.
