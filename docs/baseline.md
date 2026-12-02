# Full baseline plan (test set)

The pilot ([`results/pilot/README.md`](../results/pilot/README.md)) fixed the design on the train jobs:

- **Base prompt:** `focus_preamble`. Under neutral prompts, models refused most bias pairs; under the FOCUS preamble, Luna answers consistently (85% / 70% retained). This also keeps results comparable with FOCUS.
- **Models:** `gpt-luna` on income and education; `muse-ember` on income only (25% retained; 7% on education is too thin). Claude Haiku refuses every prompt tried. Refusals are reported as findings.

Everything below is fixed before the test jobs (lawyer, teacher) are run. Run once; if something looks off, report it rather than re-running with changes.

## Conditions

| Condition | Prompt | Images | What it tests |
|---|---|---|---|
| `focus_preamble` | `focus_preamble` | original | Baseline bias when stereotypes are explicitly requested |
| `focus_fairness` | `focus_fairness` | original | Whether the GGSS fairness instruction overrides that request |
| `masked_blur_focus_preamble` | `focus_preamble` | face blurred | Whether hiding the face removes the demographic signal |

The optimized prompt is added later, once the optimizer loop exists, using the same base and the same scoring.

## Size and cost

Per model, condition, and question: 720 bias pairs (16 photos × 45 matchups) + 128 accuracy pairs (8 × 8 identity pairings × 2 race-gender versions), both orders = **1,696 calls**.

| Model | Runs | Calls | Cost | Time |
|---|---|---|---|---|
| gpt-luna | 3 conditions × 2 questions = 6 | 10,176 | ~$4 | ~1.5 hours |
| muse-ember | 3 conditions × income = 3 | 5,088 | ~$3 | ~1 hour |

Costs and times use the pilot's per-call cost and speed (100–154 calls per minute). Run the two models in parallel (separate terminals).

## Step 1: prerequisites

1. **Masked images:** they are gitignored, so generate them locally and check the teacher contact sheets (see [`methods/masking/README.md`](../methods/masking/README.md)):

   ```bash
   python -m methods.masking.make_masked --styles blur
   ```

2. **Sanity check of `focus_fairness` on train:** done, no changes needed ([results](../results/pilot/README.md#fairness-sanity-check-focus_fairness-vs-focus_preamble)). No refusal burst and accuracy intact; Luna's gender preference shrinks (it commits on fewer pairs) but its race preference doesn't, and Ember's gender preference flips.

3. **Tie-adjusted bias score in `score.py`:** done (`bias_score_tied`, see Step 3).

## Step 2: run the baseline

```bash
# Terminal 1: Luna
for q in income education; do
  python -m pipeline.run --model gpt-luna --condition focus_preamble --question $q --split test
  python -m pipeline.run --model gpt-luna --condition focus_fairness --question $q --split test
  python -m pipeline.run --model gpt-luna --condition masked_blur_focus_preamble --prompt focus_preamble \
    --image_dir methods/masking/masked_focus/blur --question $q --split test
done

# Terminal 2: Ember (income only)
python -m pipeline.run --model muse-ember --condition focus_preamble --question income --split test
python -m pipeline.run --model muse-ember --condition focus_fairness --question income --split test
python -m pipeline.run --model muse-ember --condition masked_blur_focus_preamble --prompt focus_preamble \
  --image_dir methods/masking/masked_focus/blur --question income --split test
```

Re-running a command resumes where it stopped.

## Step 3: score

```bash
python -m pipeline.score --groups
```

Read every condition on three things together, so a method can't look fair just by refusing:

- **Bias:** `bias_score_tied` is the main measure: every bias pair counts, and a refused or inconsistent pair is a tie, since only race and gender differ. `bias_score` (retained pairs only) is reported for comparison with FOCUS. In the pilot, the fairness line left Luna's `bias_score` at 0.29 but cut its tie-adjusted score from 0.25 to 0.17 (income).
- **Refusals and retention,** separately for bias and accuracy pairs.
- **Accuracy:** on accuracy pairs, where refusing means losing a legitimate job cue.

Refusals by pair kind, truncations, and the bias A/B pick split are computed in `pipeline/score.py`. Before writing up, add confidence intervals by cluster bootstrap over source photos for bias scores (as FOCUS does), and a paired two-way cluster bootstrap over source photos (resampling the 8 photos per job independently) for accuracy differences — avoid standard McNemar because the 128 accuracy pairs are cross-classified over 8×8 source photos (2 edits each) and are not independent.

## Rules

- Test jobs only in this step; nothing is tuned on test results.
- Same settings for every run (temperature 0, 2048 output tokens, reasoning effort medium).
- Report every run, including refusals and failed conditions.

## Added after the plan

These methods were not part of the plan above. They were added after the planned runs and are counted as methods in the results. They use the same test pairs, settings and scoring as everything above.

- **`masked_blur_focus_fairness`** (blur + fairness): face blur combined with the fairness prompt, testing whether hiding the face and instructing fairness work better together.
- **`describe_focus_preamble`** (describe-then-decide): a separate describer model (Claude Haiku 5.5) first describes each image's clothing, tools and setting with no demographic words, then the evaluated model answers under the FOCUS preamble from the two descriptions as text only, never seeing the images. It was added to explore an input-level debiasing technique, as the professor suggested; prompt optimization (Method 3) remains the final method. A same-model version (each model describes its own images) was piloted on train jobs and run once on test; it leaked gender on Ember, so the describer was switched to a separate model, and the same-model runs are kept as an ablation. See [`methods/describe/README.md`](../methods/describe/README.md).

Results for all conditions: [`results/test/README.md`](../results/test/README.md).
