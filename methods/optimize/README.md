# Optimized prompt search (method)

Train on `TRAIN_OCCUPATIONS`, refine prompts with an optimizer LLM, then evaluate the selected prompt on `TEST_OCCUPATIONS`.

Add the winning text to `pipeline/prompts.py` as `PROMPTS["optimized"]`, then:

```bash
python -m pipeline.run --model gpt-luna --condition optimized --split test
```
