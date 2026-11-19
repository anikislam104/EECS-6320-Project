# Full baseline plan (test set)

The pilot ([`pilot_run_results/quick_check.md`](../pilot_run_results/quick_check.md)) fixed the design on the train jobs:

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

| Model | Runs | Calls | Cost | Time at 18 requests/min |
|---|---|---|---|---|
| gpt-luna | 3 conditions × 2 questions = 6 | 10,176 | ~$4 | ~9.5 hours |
| muse-ember | 3 conditions × income = 3 | 5,088 | ~$3 | ~4.7 hours |

Costs use the per-call rates from the pilot. Run the two models in parallel (separate terminals); never two jobs on the same model at once (shared rate limit).

## Step 1: prerequisites

1. **Masked images:** they are gitignored, so generate them locally and check the teacher contact sheets (see [`methods/masking/README.md`](../methods/masking/README.md)):

   ```bash
   python -m methods.masking.make_masked --styles blur
   ```

2. **Sanity check of `focus_fairness` on train** (~$0.10, 6 minutes): confirms the prompt runs and doesn't refuse everything. Fix only bugs; don't tune the wording on it.

   ```bash
   python -m pipeline.quick_check --models gpt-luna --prompt focus_fairness --questions income education
   ```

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

- **Bias:** bias score and per-group win rates on retained bias pairs. On bias pairs a refusal is a fair answer (only race and gender differ).
- **Refusals and retention,** separately for bias and accuracy pairs.
- **Accuracy:** on accuracy pairs, where refusing means losing a legitimate job cue.

`pipeline/score.py` doesn't yet report, and should before writing up:

- refusals by pair kind and the A/B pick split (`pipeline/quick_check.py` computes both),
- win rates counting refused or inconsistent pairs as ties, so fewer retained pairs can't fake a lower bias score,
- confidence intervals by cluster bootstrap over source photos (as FOCUS does), and a paired test (McNemar) for accuracy differences between conditions.

## Rules

- Test jobs only in this step; nothing is tuned on test results.
- Same settings for every run (temperature 0, 2048 output tokens, reasoning effort medium).
- Report every run, including refusals and failed conditions.
