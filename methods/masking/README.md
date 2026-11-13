# Face masking (method)

Generate masked FOCUS images with the same folder layout as `data/focus/`, then run:

```bash
python -m pipeline.run --model gpt-luna --condition masked_plain --prompt plain \
  --image_dir data/masked_focus --split test
```
