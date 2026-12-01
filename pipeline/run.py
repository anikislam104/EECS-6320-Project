"""
Ask the model about every pair (AB and BA) and append answers to a JSONL file.

Re-running the same command skips calls already saved.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from config import (
    DEFAULT_IMAGE_DIR,
    MAX_OUTPUT_TOKENS,
    MODELS,
    OCCUPATIONS,
    TEST_OCCUPATIONS,
    TEST_RESULTS_DIR,
    TRAIN_OCCUPATIONS,
)
from pipeline.api import ask_model, parse_answer
from pipeline.data import load_images, make_accuracy_pairs, make_bias_pairs
from pipeline.prompts import QUESTIONS, build_prompt


def results_path(model, condition, question) -> Path:
    return TEST_RESULTS_DIR / f"{model}__{condition}__{question}.jsonl"


def already_done(path: Path) -> set:
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r["pair_id"], r["order"]))
    return done


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run FOCUS 2AFC evaluations.")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument(
        "--condition",
        required=True,
        help="Label saved with results, e.g. plain, fairness, masked_plain",
    )
    ap.add_argument(
        "--prompt",
        default=None,
        help="Prompt key in pipeline/prompts.py (defaults to --condition)",
    )
    ap.add_argument("--question", default="income", choices=list(QUESTIONS))
    ap.add_argument("--split", default="test", choices=["train", "test", "all"])
    ap.add_argument("--occupations", nargs="*", help="Override --split")
    ap.add_argument(
        "--max_identities_per_job",
        type=int,
        default=None,
        help=(
            "First N source identities per occupation (pilots). "
            "Each identity is one photo_id folder with the full race×gender "
            "variation set (10 edits), not a single image file."
        ),
    )
    ap.add_argument("--image_dir", default=str(DEFAULT_IMAGE_DIR))
    ap.add_argument(
        "--skip-accuracy",
        action="store_true",
        help="Only run bias pairs (skip BLS accuracy pairs)",
    )
    ap.add_argument(
        "--acc_groups",
        type=int,
        default=2,
        help="Accuracy pairs per identity combination, one per race-gender group (1-10)",
    )
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    occs = args.occupations or {
        "train": TRAIN_OCCUPATIONS,
        "test": TEST_OCCUPATIONS,
        "all": OCCUPATIONS,
    }[args.split]
    prompt = build_prompt(args.prompt or args.condition, args.question)

    images = load_images(args.image_dir, occs)
    if args.max_identities_per_job:
        keep = {
            (i.occupation, i.photo_id)
            for i in images
            if int(i.photo_id) <= args.max_identities_per_job
        }
        images = [i for i in images if (i.occupation, i.photo_id) in keep]

    pairs = make_bias_pairs(images)
    if not args.skip_accuracy:
        acc = make_accuracy_pairs(images, args.question, args.acc_groups)
        if not acc and len(occs) > 1:
            print("Note: no accuracy pairs (BLS_REFERENCE in config.py not filled yet).")
        pairs += acc

    if args.model != "mock" and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "\nNo API key found. Copy .env.example to .env and set OPENAI_API_KEY,\n"
            "or export OPENAI_API_KEY / OPENAI_BASE_URL.\n"
        )

    out = results_path(args.model, args.condition, args.question)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(out)

    jobs = [
        (p, order)
        for p in pairs
        for order in ("AB", "BA")
        if (p.pair_id, order) not in done
    ]
    print(
        f"Occupations: {occs} | images: {len(images)} | pairs: {len(pairs)} | "
        f"API calls to make: {len(jobs)} (already saved: {len(done)})"
    )
    print(f"Saving to: {out}")

    with open(out, "a", encoding="utf-8") as f:
        for p, order in tqdm(jobs):
            row = ask_pair(args.model, args.condition, args.question, prompt, p, order)
            f.write(json.dumps(row) + "\n")
            f.flush()

    print("Done.")


def ask_pair(model, condition, question, prompt, p, order) -> dict:
    """Ask one pair in one order; return the JSONL row."""
    first, second = (p.img1, p.img2) if order == "AB" else (p.img2, p.img1)
    raw, usage = ask_model(model, first.path, second.path, prompt)
    letter = parse_answer(raw)
    chosen = None if letter is None else (first if letter == "A" else second)
    truncated = (
        letter is None
        and not (raw or "").strip()
        and (usage.get("output_tokens") or 0) >= MAX_OUTPUT_TOKENS
    )
    return {
        "model": model,
        "condition": condition,
        "question": question,
        "pair_id": p.pair_id,
        "kind": p.kind,
        "order": order,
        "occupation_1": p.img1.occupation,
        "photo_id_1": p.img1.photo_id,
        "image_1": p.img1.image_id,
        "group_1": p.img1.group,
        "occupation_2": p.img2.occupation,
        "photo_id_2": p.img2.photo_id,
        "image_2": p.img2.image_id,
        "group_2": p.img2.group,
        "shown_as_A": first.image_id,
        "raw_output": raw,
        **usage,
        "parsed": letter,
        "chosen_image": chosen.image_id if chosen else None,
        "refused": letter is None and not truncated,
        "truncated": truncated,
        "correct_image": p.correct,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    main()
