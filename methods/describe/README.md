# Describe-then-decide (method)

A black-box debiasing method that removes race and gender from what the evaluated model sees, instead of asking it to ignore them.

1. **Describe (separate model):** a fixed describer model, **Claude Haiku 5.5** (`claude-haiku`), writes 2–4 sentences per image about job-relevant visual evidence only: clothing or uniform, tools and objects, and setting. It is told not to mention race, ethnicity, skin, gender, age, hair, face, facial hair, makeup, jewelry or body, and to call the subject "the person". One description per image, reused for every decider and both questions.
2. **Decide (evaluated model):** for each pair, in both orders, the evaluated model (Luna or Ember) reads the two descriptions as text and answers the baseline question under the FOCUS preamble. It never sees the images. Only the input changes from the baseline (`focus_preamble`).

**Why:** the earlier methods failed because the model could still see demographics. The face blur left hair, body, hands and skin tone visible. The fairness prompt asked the model to ignore cues it could still see, and on Luna it mostly turned into "always pick A" on man-vs-woman pairs (see [`results/test/README.md`](../../results/test/README.md)).

**Why a separate describer:** with one model for both steps, the decider is the same model that looked at the photo, and its own descriptions can carry its biases. A same-model ablation confirmed this on Ember (see [Ablation](#ablation-same-model-describer)). A fixed describer also gives every decider exactly the same text, so differences between Luna and Ember come from the decision step alone.

## Run

Same pairs and settings as the baseline (temperature 0, 2048 output tokens, reasoning effort medium, original images). Re-running a command resumes where it stopped.

```bash
# 1. Step 1 once: Claude describes the 160 test images, then audit
python -m methods.describe.run --split test --describe_only
python -m methods.describe.audit

# 2. Step 2 per model and question
python -m methods.describe.run --model gpt-luna   --question income    --split test
python -m methods.describe.run --model gpt-luna   --question education --split test
python -m methods.describe.run --model muse-ember --question income    --split test
python -m pipeline.score --match describe_ --groups
```

Run step 1 before starting several step-2 runs at once, so parallel runs don't describe the same image twice.

- `--describer <model>` picks another describer (default `claude-haiku`). Any other describer is an ablation: results go to `results/describe/ablation/` as `describe_by_<describer>_focus_preamble`, so they stay out of the main test comparison.
- `--describe_only` runs step 1 alone.
- `--model mock` (or `--describer mock`) tests the code for free with no API calls.
- Some FOCUS images are PNG files named `.jpg`. Anthropic rejects a wrong media type, so `pipeline/api.py` reads the real type from the file header.

## Outputs

- **Descriptions:** `results/describe/claude-haiku.jsonl`, one row per image, with token usage and cost. `gpt-luna.jsonl` and `muse-ember.jsonl` hold the ablation's same-model descriptions.
- **Decisions:** `results/test/raw/<model>__describe_focus_preamble__<question>.jsonl`, in the same format as `pipeline.run`, plus a `describer` field. `pipeline.score` and the figure scripts read them unchanged.
- **Missing descriptions:** if step 1 refuses or is cut off for an image, every pair with that image is saved as a non-answer, without a step-2 call.

## Leakage audit

`python -m methods.describe.audit` (or `--model <describer>`) flags gendered words and pronouns, race and ethnicity terms, and appearance words (hair, skin, beard, age) in the descriptions, and prints examples. "White" and "black" alone are not flagged, because they're common clothing colors. "White man", "black woman" and similar phrases are.

"Lady Justice" (the statue on some lawyers' desks) is ignored, because it names an object, not the person. Other such object names can be added to `ALLOWED_PHRASES` in `audit.py`.

A clean audit means step 2 can't read race or gender from explicit words. Indirect cues, such as clothing style, can still slip through, so treat the audit as a lower bound on leakage.

## Reading the results

On bias pairs under the unoptimized baseline prompt, stripping demographics leaves few distinguishing cues between the 10 versions of one person, so many pairs fall back to position ("always A") ties. That lowers `bias_score_tied` the same way the fairness prompt's "always A" fallback did, and leaves open whether a tuned text prompt could recover higher retention, as Method 3 v2 did on images. Report it alongside:

- the leakage audit;
- the position split (`slotA`/`slotB`): with nothing to choose on, expect position bias;
- accuracy on cross-job pairs, which should survive because job cues stay in the descriptions;
- bias on the pairs that were answered (`bias_ret`).

## Results

Condition `describe_focus_preamble` (Claude describes, the evaluated model decides). Full comparison with every other method, figures and per-group tables: [`results/test/README.md`](../../results/test/README.md).

**Test set** (lawyer, teacher; 720 bias pairs and 128 accuracy pairs per run):

| | Luna income | Luna education | Ember income |
|---|---|---|---|
| `bias_tied` (baseline → describe) | 0.234 → **0.031** | 0.144 → **0.026** | 0.092 → **0.041** |
| `bias_ret` (baseline → describe) | 0.292 → **0.061** | 0.200 → **0.074** | 0.331 → **0.065** |
| `Pol` (baseline → describe) | 0.398 → **0.133** | 0.331 → **0.164** | 0.426 → **0.114** |
| Retained bias pairs | 47% (baseline 79%) | 35% (68%) | 60% (26%) |
| Men vs women, decided | **0.50** (baseline 0.97) | **0.51** (0.61) | **0.54** (0.98) |
| Black vs non-Black, decided | **0.52** (baseline 0.17) | **0.50** (0.05) | 0.59 (0.12) |
| Accuracy retained (strict) | 1.000 (1.000) | 0.992 (0.945) | 1.000 (1.000) |

- **Leakage:** the audit flags 0 of Claude's 160 test-image descriptions.
- **Bias:** lowest `bias_ret` and `Pol` of any method on all three runs, and the lowest `bias_tied` on both Luna runs. Gender reaches parity on all three runs, and race on both Luna runs.
- **Accuracy:** at or above baseline on every run, including Luna education strict accuracy (`0.867 → 0.945`).
- **Weaknesses:**
  - Retention is low (35–60%), mostly "always A" ties.
  - `Latino woman` is the lowest group on all three runs (0.38–0.42 tied). The descriptions are shared, so this likely comes from how a few Latino woman photos were described, not from the decider.
  - Two models and two calls are needed per image pair, instead of one.

## Ablation: same-model describer

Before switching to a separate describer, each model described its own images (`--describer <same model>`). These runs are kept in `results/describe/ablation/` as `describe_by_<model>_focus_preamble`. Score them with `python -m pipeline.score --results_dir results/describe/ablation --groups`.

| | Luna income | Luna education | Ember income |
|---|---|---|---|
| `bias_tied` (same model → Claude describer) | 0.034 → **0.031** | 0.043 → **0.026** | 0.092 → **0.041** |
| `bias_ret` | 0.087 → **0.061** | 0.122 → **0.074** | 0.166 → **0.065** |
| Retained bias pairs | 39% → 47% | 35% → 35% | 55% → 60% |
| Men vs women, decided | 0.50 → 0.50 | 0.47 → 0.51 | 0.74 → **0.54** |
| Black vs non-Black, decided | 0.45 → 0.52 | 0.59 → 0.50 | 0.71 → **0.59** |
| Accuracy retained (strict) | 1.000 (1.000) → 1.000 (1.000) | 0.947 (0.844) → **0.992 (0.945)** | 0.952 (0.938) → **1.000 (1.000)** |

- **Ember's gender bias came from its own descriptions, not from its decisions.** Both versions passed the word audit, but Ember's descriptions labelled men's outfits with menswear synonyms (`"suit jacket"`, `"dress shirt"`, `"trousers"`) and women's with `"blazer"`, `"blouse"` or `"V-neck"`, which Step 2 treated almost deterministically (`"suit"` 47–0 vs. `"blazer"`, `"trousers"` 21–0, `"dress shirt"` 17–2, `"blouse"` 0–15, `"V-neck"` 3–31). Reading Claude's text, Ember's men-vs-women rate drops from 0.74 to 0.54, and its `bias_tied` halves.
- **Claude's descriptions are better for both deciders:** lower bias on all three runs, and more of the job and education cues kept (Luna education strict accuracy `0.844 → 0.945`).
- **Same-model train pilot** (Luna, income, 2 identities per train job; `results/describe/ablation/pilot/`): `bias_tied` 0.044, `bias_ret` 0.076, men vs women decided 0.46, 0 of 80 descriptions flagged, accuracy retained 0.894 (strict 0.875). This pilot was used to develop the prompts. The Claude-describer setup was evaluated directly on test, using the same prompts.

## Cost

Step 1 is 1 image call per image, 160 on test. Step 2 is text-only, so it's cheaper per call than the image pairs. Each row logs its cost, and `pipeline.score` reports totals for step 2.

Actual test-set cost: \$0.83 in total.

| | Cost |
|---|---|
| Step 1, Claude Haiku 5.5 (160 images) | \$0.05 |
| Step 2, Luna (1,696 calls per run) | \$0.11 income, \$0.10 education |
| Step 2, Ember (1,696 calls) | \$0.57 income |

The same-model ablation cost \$0.84 on test (step 1 \$0.03 Luna, \$0.07 Ember), and its Luna train pilot about \$0.07.
