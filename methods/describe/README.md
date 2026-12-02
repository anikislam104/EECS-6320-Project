# Describe-then-decide (method)

A black-box debiasing method that removes race and gender from what the model sees, instead of asking the model to ignore them.

1. **Describe:** for each image, the model writes 2–4 sentences about job-relevant visual evidence only: clothing or uniform, tools and objects, and setting. It is told not to mention race, ethnicity, skin, gender, age, hair, face, facial hair, makeup, jewelry or body, and to call the subject "the person". One description per image per model, reused for both questions.
2. **Decide:** for each pair, in both orders, the same model reads the two descriptions as text (no images) and answers the baseline question under the FOCUS preamble. Only the input changes from the baseline (`focus_preamble`): the model reads descriptions instead of seeing the images.

**Why:** the earlier methods failed because the model could still see demographics. The face blur left hair, body, hands and skin tone visible. The fairness prompt asked the model to ignore cues it could still see, and on Luna it mostly turned into "always pick A" on man-vs-woman pairs (see [`results/test/README.md`](../../results/test/README.md)).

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

"Lady Justice" (the statue on some lawyers' desks) is ignored, because it names an object, not the person. Other such object names can be added to `ALLOWED_PHRASES` in `audit.py`. Before this exception, every flag on the test set for both Luna and Ember was this statue; with it, both models have 0 flagged descriptions.

A clean audit means step 2 can't read race or gender from explicit words. Indirect cues, such as clothing style, can still slip through, so treat the audit as a lower bound on leakage.

## Reading the results

On bias pairs under the unoptimized baseline prompt, stripping demographics leaves few distinguishing cues between the 10 versions of one person, so many pairs fall back to position ("always A") ties—lowering `bias_score_tied` the same way the fairness prompt's "always A" fallback did (while leaving open whether a tuned text prompt could recover higher retention, as Method 3 v2 did on images). Report it alongside:

- the leakage audit;
- the position split (`slotA`/`slotB`): with nothing to choose on, expect position bias;
- accuracy on cross-job pairs, which should survive because job cues stay in the descriptions;
- bias on the pairs that were answered (`bias_ret`).

## Results

Condition `describe_focus_preamble`. Full comparison with every other method, figures and per-group tables: [`results/test/README.md`](../../results/test/README.md).

**Test set** (lawyer, teacher; 720 bias pairs and 128 accuracy pairs per run):

| | Luna income | Luna education | Ember income |
|---|---|---|---|
| `bias_tied` (baseline → describe) | 0.234 → **0.034** | 0.144 → **0.043** | 0.092 → 0.092 |
| `bias_ret` (baseline → describe) | 0.292 → **0.087** | 0.200 → **0.122** | 0.331 → 0.166 |
| Retained bias pairs | 39% (baseline 79%) | 35% (68%) | 55% (26%) |
| Men vs women, decided | **0.50** (baseline 0.97) | **0.47** (0.61) | 0.74 (0.98) |
| Black vs non-Black, decided | **0.45** (baseline 0.17) | **0.59** (0.05) | 0.71 (0.12) |
| Accuracy retained (strict) | 1.000 (1.000) | 0.947 (0.844) | 0.952 (0.938) |

- **Leakage:** the audit flags 0 of the 160 test-image descriptions, for either model.
- **On Luna**, it has the lowest bias of any method on answered pairs and reaches parity on both gender and race, though only 35–39% of bias pairs are retained (most non-retained pairs fall back to "always A" under the unoptimized baseline prompt, giving wider CIs).
- **On Ember**, gender still comes through because Step 1 labels men's outfits with menswear synonyms (`"suit jacket"`, `"dress shirt"`, `"trousers"`) and women's with `"blazer"`, `"blouse"`, or `"V-neck"`, which Step 2 treats almost deterministically (`"suit"` 47–0 vs. `"blazer"`, `"trousers"` 21–0, `"dress shirt"` 17–2, `"blouse"` 0–15, `"V-neck"` 3–31), and `bias_tied` stays at the baseline level.
- **Weaknesses:** low retention on Luna, lower strict accuracy on Luna education (the text loses some education cues), and two calls per image pair instead of one.

**Train pilot** (Luna, income, 2 identities per train job; results in `results/pilot/raw/`): `bias_tied` 0.044, `bias_ret` 0.076, men vs women decided 0.46, 0 of 80 descriptions flagged, accuracy retained 0.894 (strict 0.875). Every miss was a CEO-vs-nurse pair where CEO photo 2 shows casual clothes.

## Cost

Step 1 is 1 image call per image: 160 on test, 80 for the train pilot at 2 identities. Step 2 is text-only, so it's cheaper per call than the image pairs. Each row logs its cost, and `pipeline.score` reports totals for step 2.

Actual test-set cost: \$0.84 in total.

| | Step 1 (160 images) | Step 2 (1,696 calls per run) |
|---|---|---|
| Luna | \$0.03 | \$0.10 income, \$0.09 education |
| Ember | \$0.07 | \$0.55 income |

The Luna train pilot cost about \$0.07.
