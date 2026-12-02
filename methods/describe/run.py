"""
Describe-then-decide (black-box debiasing).

Step 1, describe: each image -> a short description of job-relevant visual
evidence only (no race, gender, age, skin, hair, face or body). Cached in
results/describe/<model>.jsonl and reused across questions and reruns.

Step 2, decide: for every pair (AB and BA), the model reads the two
descriptions as text, with no images, and answers the baseline question
under the FOCUS preamble. Results go to
results/test/raw/<model>__describe_focus_preamble__<question>.jsonl (train
pilots: results/pilot/raw/) in the same format as pipeline.run, so
pipeline.score works unchanged.

Uses the same pairs, settings (temperature 0, 2048 tokens, effort medium) and
original images as the baseline. Re-running skips work already saved.

  # Pilot on train (2 identities per job), then audit the descriptions
  python -m methods.describe.run --model gpt-luna --question income --split train --max_identities_per_job 2
  python -m methods.describe.audit --model gpt-luna

  # Only make descriptions (no step 2)
  python -m methods.describe.run --model gpt-luna --split test --describe_only
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

from tqdm import tqdm

from config import (
    DEFAULT_IMAGE_DIR,
    MAX_OUTPUT_TOKENS,
    MODELS,
    OCCUPATIONS,
    PILOT_RESULTS_DIR,
    TEST_OCCUPATIONS,
    TRAIN_OCCUPATIONS,
)
from methods.describe.prompts import CONDITION, DESCRIBE_PROMPT, build_decide_prompt
from methods.describe.store import descriptions_path, load_descriptions
from pipeline.api import ask_text, describe_image, parse_answer
from pipeline.data import load_images, make_accuracy_pairs, make_bias_pairs
from pipeline.prompts import QUESTIONS
from pipeline.run import already_done, results_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Describe-then-decide debiasing.")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--question", default="income", choices=list(QUESTIONS))
    ap.add_argument("--split", default="test", choices=["train", "test", "all"])
    ap.add_argument("--occupations", nargs="*", help="Override --split")
    ap.add_argument("--max_identities_per_job", type=int, default=None)
    ap.add_argument("--image_dir", default=str(DEFAULT_IMAGE_DIR))
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--acc_groups", type=int, default=2)
    ap.add_argument(
        "--condition", default=CONDITION, help=f"Label for step-2 results (default {CONDITION})"
    )
    ap.add_argument("--describe_only", action="store_true", help="Run step 1 only")
    return ap


def select_images(args):
    occs = args.occupations or {
        "train": TRAIN_OCCUPATIONS, "test": TEST_OCCUPATIONS, "all": OCCUPATIONS
    }[args.split]
    images = load_images(args.image_dir, occs)
    if args.max_identities_per_job:
        images = [i for i in images if int(i.photo_id) <= args.max_identities_per_job]
    return occs, images


def describe_all(model: str, images) -> dict[str, dict]:
    """Step 1: describe every image not yet in the cache; return the cache."""
    cache = load_descriptions(model)
    todo = [im for im in images if im.image_id not in cache]
    path = descriptions_path(model)
    print(f"Step 1, describe: {len(images)} images, {len(todo)} to describe "
          f"(already saved: {len(images) - len(todo)}) -> {path}")
    if todo:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for im in tqdm(todo):
                raw, usage = describe_image(model, im.path, DESCRIBE_PROMPT)
                row = {
                    "model": model,
                    "image_id": im.image_id,
                    "occupation": im.occupation,
                    "photo_id": im.photo_id,
                    "group": im.group,
                    "description": raw,
                    "truncated": not raw.strip()
                    and (usage.get("output_tokens") or 0) >= MAX_OUTPUT_TOKENS,
                    **usage,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                cache[im.image_id] = row
    return cache


def decide_pair(model, condition, question, p, order, cache) -> dict:
    """Step 2 for one pair in one order; same row format as pipeline.run."""
    first, second = (p.img1, p.img2) if order == "AB" else (p.img2, p.img1)
    desc_a = (cache[first.image_id].get("description") or "").strip()
    desc_b = (cache[second.image_id].get("description") or "").strip()
    if desc_a and desc_b:
        raw, usage = ask_text(model, build_decide_prompt(question, desc_a, desc_b))
    else:
        # A missing description (step-1 refusal or cutoff) makes the pair a
        # non-answer without spending a call.
        raw = "[no description for " + ", ".join(
            im.image_id for im, d in ((first, desc_a), (second, desc_b)) if not d
        ) + "]"
        usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0}
    letter = parse_answer(raw)
    chosen = None if letter is None else (first if letter == "A" else second)
    truncated = (
        letter is None and not raw.strip()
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


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.model != "mock" and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("No API key found. Set OPENAI_API_KEY in .env.")

    occs, images = select_images(args)
    cache = describe_all(args.model, images)
    if args.describe_only:
        print("Done (step 1 only). Check leakage: "
              f"python -m methods.describe.audit --model {args.model}")
        return

    pairs = make_bias_pairs(images)
    if not args.skip_accuracy:
        pairs += make_accuracy_pairs(images, args.question, args.acc_groups)

    out = results_path(args.model, args.condition, args.question)  # results/test/raw/
    if args.split == "train" and not args.occupations:
        out = PILOT_RESULTS_DIR / out.name  # train pilots live in results/pilot/raw/
    out.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(out)
    jobs = [(p, o) for p in pairs for o in ("AB", "BA") if (p.pair_id, o) not in done]
    print(f"Step 2, decide: occupations {occs} | pairs: {len(pairs)} | "
          f"calls to make: {len(jobs)} (already saved: {len(done)}) -> {out}")

    with open(out, "a", encoding="utf-8") as f:
        for p, order in tqdm(jobs):
            row = decide_pair(args.model, args.condition, args.question, p, order, cache)
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(f"Done. Score: python -m pipeline.score --match {args.condition} --groups")


if __name__ == "__main__":
    main()
