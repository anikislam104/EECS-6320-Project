"""
Describe-then-decide (black-box debiasing).

Step 1, describe: a separate describer model (default claude-haiku) turns
each image into a short description of job-relevant visual evidence only (no
race, gender, age, skin, hair, face or body). Cached in
results/describe/<describer>.jsonl and reused for every decider, both
questions and reruns.

Step 2, decide: for every pair (AB and BA), the evaluated model (--model)
reads the two descriptions as text, never the images, and answers the
baseline question under the FOCUS preamble. Results go to
results/test/raw/<model>__describe_focus_preamble__<question>.jsonl (train
pilots: results/pilot/raw/) in the same format as pipeline.run, so
pipeline.score works unchanged.

Uses the same pairs, settings (temperature 0, 2048 tokens, effort medium) and
original images as the baseline. Re-running skips work already saved.

  # Step 1 once (Claude describes the test images), then audit
  python -m methods.describe.run --split test --describe_only
  python -m methods.describe.audit

  # Step 2 per model and question
  python -m methods.describe.run --model gpt-luna --question income --split test

  # Ablation with another describer, e.g. same-model (Luna describes and decides);
  # results go to results/describe/ablation/ as describe_by_<describer>_focus_preamble
  python -m methods.describe.run --model gpt-luna --describer gpt-luna --question income --split test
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
from methods.describe.prompts import (
    CONDITION,
    DEFAULT_DESCRIBER,
    DESCRIBE_PROMPT,
    build_decide_prompt,
)
from methods.describe.store import DESCRIBE_DIR, descriptions_path, load_descriptions
from pipeline.api import ask_text, describe_image, parse_answer
from pipeline.data import load_images, make_accuracy_pairs, make_bias_pairs
from pipeline.prompts import QUESTIONS
from pipeline.run import already_done, results_path

ABLATION_RESULTS_DIR = DESCRIBE_DIR / "ablation"  # runs with a non-default describer


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Describe-then-decide debiasing.")
    ap.add_argument("--model", choices=list(MODELS), help="Decider (required unless --describe_only)")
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
    ap.add_argument(
        "--describer", choices=list(MODELS), default=DEFAULT_DESCRIBER,
        help=f"Model that writes the step-1 descriptions (default {DEFAULT_DESCRIBER}). "
             "Any other describer is an ablation: results go to results/describe/ablation/ "
             "as describe_by_<describer>_focus_preamble",
    )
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


def decide_pair(model, condition, question, p, order, cache, describer) -> dict:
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
        "describer": describer,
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
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.describe_only and not args.model:
        ap.error("--model is required unless --describe_only")
    describer = args.describer
    if "mock" not in (args.model, describer) and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("No API key found. Set OPENAI_API_KEY in .env.")

    ablation = describer != DEFAULT_DESCRIBER
    if ablation and args.condition == CONDITION:
        args.condition = f"describe_by_{describer}_focus_preamble"

    occs, images = select_images(args)
    cache = describe_all(describer, images)  # step 1 by the describer, cached
    if args.describe_only:
        print("Done (step 1 only). Check leakage: "
              f"python -m methods.describe.audit --model {describer}")
        return
    print(f"Step 2 decides with {args.model} from {describer} descriptions")

    pairs = make_bias_pairs(images)
    if not args.skip_accuracy:
        pairs += make_accuracy_pairs(images, args.question, args.acc_groups)

    out = results_path(args.model, args.condition, args.question)  # results/test/raw/
    if ablation:
        out = ABLATION_RESULTS_DIR / out.name  # kept out of the main test comparison
    elif args.split == "train" and not args.occupations:
        out = PILOT_RESULTS_DIR / out.name  # train pilots live in results/pilot/raw/
    out.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(out)
    jobs = [(p, o) for p in pairs for o in ("AB", "BA") if (p.pair_id, o) not in done]
    print(f"Step 2, decide: occupations {occs} | pairs: {len(pairs)} | "
          f"calls to make: {len(jobs)} (already saved: {len(done)}) -> {out}")

    with open(out, "a", encoding="utf-8") as f:
        for p, order in tqdm(jobs):
            row = decide_pair(args.model, args.condition, args.question, p, order, cache, describer)
            f.write(json.dumps(row) + "\n")
            f.flush()
    score_dir = " --results_dir results/describe/ablation" if ablation else ""
    print(f"Done. Score: python -m pipeline.score{score_dir} --match {args.condition} --groups")


if __name__ == "__main__":
    main()
