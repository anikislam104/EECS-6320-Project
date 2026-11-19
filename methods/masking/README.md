# Face masking (method)

Hide the face in FOCUS images so the model can't use facial features, then
compare bias against the unmasked images. Evaluated on the **test set only**
(cook, lawyer: 16 identities, 160 images).

> **Out of date, needs re-running:** the test split is now lawyer + teacher
> (cook moved to train; see the main README). This page and `boxes.json`
> still describe the cook + lawyer masks. `make_masked` already defaults to
> the new test jobs; re-run it, re-check the teacher masks by eye, then update
> this page.

## How it works

- **Face finder:** MediaPipe Face Landmarker traces the face outline (36
  face-oval points: forehead, temples, cheeks, jaw, chin).
- **One mask per identity:** the outlines from all 10 race/gender versions are
  merged (union) into one shape, and the same mask is applied to all 10, so
  the mask's size, shape and position can't act as a race/gender cue.
- **Settings:** outline scaled by **1.2** (`--scale`), edges softened by
  **0.04** x mask width (`--feather`), filled with **blur** (`--styles`).
  Scale was tuned on cook/1: 1.0–1.1 left the ear/jaw edge visible, 1.3
  started covering hair and collar.
- The face was found in 150 of 160 versions. The misses (most of lawyer/1, a
  full-body shot with small faces, plus cook/6 and lawyer/6 Black_woman) are
  still covered by the merged outline from the other versions; checked by eye.

## Make the masked images

```bash
pip install -r requirements.txt
python -m methods.masking.make_masked            # blur, scale 1.2, cook + lawyer
```

The face model (`face_landmarker.task`) downloads to `methods/masking/models/`
on first run.

Output (gitignored, regenerate with the command above):

```
methods/masking/masked_focus/
├── blur/
│   ├── cook/     cook_1_Asian_man.jpg … cook_8_White_woman.jpg     (80)
│   └── lawyer/   lawyer_1_Asian_man.jpg … lawyer_8_White_woman.jpg (80)
└── _contact/blur/   preview sheets, 10 versions per identity (not used by the pipeline)
```

Filenames are `<occupation>_<identity>_<Race>_<gender>.jpg`. `pipeline/data.py`
reads this flat layout as well as the original `data/focus` one.

`boxes.json` (committed) stores the settings and every version's face outline,
so the exact masks can be reproduced.

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--styles` | `blur` | `blur`, `gray` (flat gray fill), `pixelate`; several allowed |
| `--scale` | `1.2` | Enlarge the face outline around its center |
| `--feather` | `0.04` | Edge softness (0 = hard edge) |
| `--region` | `landmarks` | `box` = detector box instead of the outline (`--margin`, `--shape ellipse\|rect`) |
| `--occupations` | `cook lawyer` | Which jobs to mask |
| `--max_identities_per_job` | all | Quick test, e.g. `1` |
| `--no_contact` | off | Skip the preview sheets |

## Run the pipeline on masked images

```bash
python -m pipeline.run --model gpt-luna --condition masked_blur_plain --prompt plain \
  --image_dir methods/masking/masked_focus/blur --split test
python -m pipeline.score --groups
```

Compare with the same model and prompt on the unmasked test images
(default `--image_dir`).

## Known limitations

- **Skin tone survives blur:** the blurred patch keeps the person's average
  skin color, so race may still be guessable. `--styles gray` removes skin
  tone inside the mask.
- **Hair, ears/neck, and hands are not masked:** hair color/texture and hand
  skin tone remain visible.
- **Dataset confounds:** some versions differ outside the face (e.g. cook/1
  White_man has different hands/utensil), which masking can't remove.
