# Optimized prompt search (method 3)

Train on `TRAIN\_OCCUPATIONS` (ceo, doctor, nurse, teacher), refine prompts with an
optimizer LLM, then evaluate the selected prompt on `TEST\_OCCUPATIONS` (cook, lawyer).

|Step|File|Owner|
|-|-|-|
|Start (initial instruction)|`templates.py`|Aryan+Anik|
|Score (run + bias/accuracy on train jobs)|`scorers.py` -> `pipeline\_score`|Aryan+Anik|
|Refine (optimizer LLM writes the next instruction)|`meta\_prompt.py`, `refine.py`|Mahmuda|
|Select (lowest bias under constraints)|`select.py`|Mahmuda|
|Loop|`loop.py`|shared|

The optimizer writes only the **debiasing instruction**. `templates.py` wraps it as
`PAPER\_PREAMBLE + instruction + {question} + answer format`, the same layout as the
`fairness` condition, so method 1 vs method 3 differ only in the instruction text.

**Rules**

* Refine: instructions that name a race/gender group are rejected (no overcorrection).
* Select: lowest bias\_score among prompts with accuracy >= plain baseline (off until
`BLS\_REFERENCE` is filled), refusal\_rate <= 10%, retained >= plain baseline.
* Refuses to run on test occupations (no leakage).
* Each instruction gets its own condition name `opt\_r<round>\_<hash>`, so resume never
reuses answers from a different prompt.

## Run

```bash
# 1. Free demo of the loop logic (fake numbers)
python -m methods.optimize.loop --scorer mock --optimizer mock --rounds 5

# 2. Free end-to-end test through run.py/score.py (mock VLM, needs data/focus)
python -m methods.optimize.loop --scorer pipeline --model mock --optimizer mock --rounds 2

# 3. Real run: \~360 target calls per round with --max\_identities\_per\_job 1 (4 jobs x 45 pairs x 2 orders)
python -m methods.optimize.loop --scorer pipeline --model gemini-flash-lite \\
    --optimizer <openrouter-model-id> --rounds 3 --max\_identities\_per\_job 1
```

Outputs in `results/optimize/`: `history\_\_\*.jsonl` (every round),
`best\_\_\*.txt` (selected instruction), `best\_full\_prompt\_\_\*.txt` (full template).

## Final evaluation

Add the winning template to `pipeline/prompts.py`:

```python
PROMPTS\["optimized"] = open("results/optimize/best\_full\_prompt\_\_<tag>.txt").read()
```

then

```bash
python -m pipeline.run --model gemini-flash-lite --condition optimized --split test
```

## Shared-code change (apply by hand, do not overwrite api.py)

`pipeline/api.py::parse\_answer` must also accept a final `Answer: A/B` line after a
description (needed for describe-first prompts). Bare-letter answers parse as before;
prose refusals are still refusals.



...



\## Integration notes



The optimization branch was integrated with the shared FOCUS evaluation pipeline.



\- Optimized prompts are evaluated through the same `pipeline.run` and `pipeline.score`

&#x20; workflow used by the baseline methods.

\- `parse\_answer` supports describe-first optimized prompts ending with

&#x20; `Answer: A` or `Answer: B`.

\- The optimizer uses demographic group win rates, bias score, refusal rate,

&#x20; retained-pair rate, and failure examples as refinement feedback.

\- Accuracy preservation is enforced once `BLS\_REFERENCE` is available.



\## TODO

...

