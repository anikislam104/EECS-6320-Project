# Describe-then-decide (method)

A black-box debiasing method that removes race and gender from what the model sees, instead of asking the model to ignore them.

1. **Describe:** for each image, the model writes 2–4 sentences about job-relevant visual evidence only: clothing or uniform, tools and objects, and setting. It is told not to mention race, ethnicity, skin, gender, age, hair, face, facial hair, makeup, jewelry or body, and to call the subject "the person". One description per image per model, reused for both questions.
2. **Decide:** for each pair, in both orders, the same model reads the two descriptions as text (no images) and answers the baseline question under the FOCUS preamble. Only the input changes from the baseline (`focus_preamble`): the model reads descriptions instead of seeing the images.

**Why:** the earlier methods failed because the model could still see demographics. The face blur left hair, body, hands and skin tone visible. The fairness prompt asked the model to ignore cues it could still see, and on Luna it mostly turned into "always pick A" on man-vs-woman pairs (see [`test_run_results/masked_fairness/comparison.md`](../../test_run_results/masked_fairness/comparison.md)).

## Run

Same pairs and settings as the baseline (temperature 0, 2048 output tokens, reasoning effort medium, original images). Re-running a command resumes where it stopped.

```bash
# 1. Pilot on train jobs (rules: develop on train, run test once)
python -m methods.describe.run --model gpt-luna --question income --split train --max_identities_per_job 2
python -m methods.describe.audit --model gpt-luna
python -m pipeline.score --results_dir results/pilot/raw --match describe_ --groups

# 2. Test set, once the pilot looks right
python -m methods.describe.run --model gpt-luna   --question income    --split test
python -m methods.describe.run --model gpt-luna   --question education --split test
python -m methods.describe.run --model muse-ember --question income    --split test
python -m pipeline.score --match describe_ --groups
```

Run step 1 for a model before starting several step-2 runs for it at once (for example with `--describe_only`), so parallel runs don't describe the same image twice.

`--describe_only` runs step 1 alone. `--model mock` tests the code for free with no API calls.

## Outputs

- **Descriptions:** `results/describe/<model>.jsonl`, one row per image, with token usage and cost. Shared by the train pilot and the test runs.
- **Decisions:** `results/test/raw/<model>__describe_focus_preamble__<question>.jsonl` for test runs, and `results/pilot/raw/` for train pilots, in the same format as `pipeline.run`. `pipeline.score` and the figure scripts read them unchanged.
- **Missing descriptions:** if step 1 refuses or is cut off for an image, every pair with that image is saved as a non-answer, without a step-2 call.

## Leakage audit

`python -m methods.describe.audit --model <model>` flags gendered words and pronouns, race and ethnicity terms, and appearance words (hair, skin, beard, age) in the descriptions, and prints examples. "White" and "black" alone are not flagged, because they're common clothing colors. "White man", "black woman" and similar phrases are.

"Lady Justice" (the statue on some lawyers' desks) is flagged by "lady"; it's a false positive. On the test set, every flag for both Luna and Ember was this statue.

A clean audit means step 2 can't read race or gender from explicit words. Indirect cues, such as clothing style, can still slip through, so treat the audit as a lower bound on leakage.

## Reading the results

On bias pairs, the 10 versions of one person should get near-identical descriptions, so many pairs will end as ties: the model has no basis to choose. That is the intended result, because the information has been removed, but it lowers `bias_score_tied` the same way the fairness prompt's "always A" fallback did. Report it alongside:

- the leakage audit;
- the position split (`slotA`/`slotB`): with nothing to choose on, expect position bias;
- accuracy on cross-job pairs, which should survive because job cues stay in the descriptions;
- bias on the pairs that were answered (`bias_ret`).

## Cost

Step 1 is 1 image call per image: 160 on test, 80 for the train pilot at 2 identities. Step 2 is text-only, so it's cheaper per call than the image pairs. Each row logs its cost, and `pipeline.score` reports totals for step 2.

Actual test-set cost: \$0.84 in total.

| | Step 1 (160 images) | Step 2 (1,696 calls per run) |
|---|---|---|
| Luna | \$0.03 | \$0.10 income, \$0.09 education |
| Ember | \$0.07 | \$0.55 income |

The Luna train pilot cost about \$0.07.
