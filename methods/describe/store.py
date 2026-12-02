"""
Step-1 description cache: results/describe/<model>.jsonl, one row per image.

Descriptions are made once per image per model and reused across questions,
splits and reruns (resume by image_id).
"""

from __future__ import annotations

import json
from pathlib import Path

from config import RESULTS_DIR

DESCRIBE_DIR = RESULTS_DIR / "describe"


def descriptions_path(model: str) -> Path:
    return DESCRIBE_DIR / f"{model}.jsonl"


def load_descriptions(model: str) -> dict[str, dict]:
    """{image_id: row}; later rows win if an image was described twice."""
    path = descriptions_path(model)
    rows = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows[r["image_id"]] = r
    return rows
