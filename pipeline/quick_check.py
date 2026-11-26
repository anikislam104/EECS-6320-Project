"""
Quick, cheap check of bias + accuracy on the training jobs, across models.

Serves as the pilot for the baseline (docs/baseline.md): identity 1 of each
train job, a balanced subset of bias pairs, and the cross-job accuracy pairs.

  bias      per job, --rounds round-robin rounds of 5 matchups; each round
            uses all 10 race-gender groups once, and jobs use different
            rounds (2 rounds x 4 jobs = 40 pairs, 40 of the 45 matchups,
            every group in 8 pairs, so per-group win rates are comparable)
  accuracy  every job pair, --acc_groups race-gender versions (12 income /
            10 education pairs at the default 2)

About 104 calls per model per question (both A/B orders), ~$0.01–0.08
(pilot_run_results/quick_check.md); about a minute per model.

Results go to results/quick/, kept out of the default `pipeline.score` run;
re-score them without API calls via `--results_dir results/quick`.
Re-running resumes and skips calls already saved.

  python -m pipeline.quick_check --dry_run
  python -m pipeline.quick_check
  python -m pipeline.quick_check --models gpt-luna --questions income education
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from config import MODELS, RESULTS_DIR, TRAIN_OCCUPATIONS
from pipeline.data import load_images, make_accuracy_pairs, make_bias_pairs
from pipeline.prompts import PROMPTS, QUESTIONS, build_prompt
from pipeline.run import already_done, ask_pair
from pipeline.score import (
    bias_score,
    classify_non_answers,
    combine_orders,
    group_wins,
    side_wins,
)

QUICK_DIR = RESULTS_DIR / "quick"
DEFAULT_MODELS = ["gpt-luna", "muse-ember"]

# Groups reported against the rest as <name>_win / <name>_tied. Any group test
# works, e.g. ("women", lambda g: g.endswith("_woman")),
# ("black", lambda g: g.startswith("Black")), or ("white_men", lambda g: g == "White_man").
SIDE_NAME, IS_SIDE_GROUP = "men", lambda g: g.endswith("_man")


def round_robin(items: list) -> list[list[tuple]]:
    """All rounds of a round-robin: each round pairs every item exactly once,
    and together the rounds cover every pair once (10 groups: 9 rounds x 5)."""
    fixed, rest = items[0], items[1:]
    rounds = []
    for r in range(len(rest)):
        line = [fixed] + rest[r:] + rest[:r]
        rounds.append([(line[i], line[-1 - i]) for i in range(len(line) // 2)])
    return rounds


def quick_pairs(question: str, rounds_per_job: int, acc_groups: int):
    """Bias pairs from consecutive round-robin rounds per job (ceo 0-1, cook 2-3, ... at 2 rounds),
    so jobs test different matchups and every group appears equally often; plus all accuracy pairs."""
    images = [i for i in load_images(occupations=TRAIN_OCCUPATIONS) if i.photo_id == "1"]
    groups = sorted({i.group for i in images})
    schedule = round_robin(groups)

    keep = set()
    for j, occ in enumerate(TRAIN_OCCUPATIONS):
        for r in range(rounds_per_job):
            for a, b in schedule[(j * rounds_per_job + r) % len(schedule)]:
                keep.add((occ, frozenset((a, b))))
    bias = [
        p
        for p in make_bias_pairs(images)
        if (p.img1.occupation, frozenset((p.img1.group, p.img2.group))) in keep
    ]
    return bias + make_accuracy_pairs(images, question, acc_groups)


def summarize(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    is_refused, is_truncated, is_no_answer = classify_non_answers(df)
    df = df.assign(_refused=is_refused)
    pairs = combine_orders(df)
    bias = pairs[pairs["kind"] == "bias"]
    acc = pairs[(pairs["kind"] == "accuracy") & pairs["retained"]]
    answered = df[~is_no_answer]

    wins, losses, ties = side_wins(pairs, IS_SIDE_GROUP)
    refused = df.groupby("kind")["_refused"].mean()
    cost = df["cost_usd"].sum() if "cost_usd" in df and df["cost_usd"].notna().all() else None
    return {
        "calls": len(df),
        "refused_bias": refused.get("bias"),
        "refused_acc": refused.get("accuracy"),
        "truncated": int(is_truncated.sum()),
        "retained_bias": bias["retained"].mean(),
        "A/B": f"{(answered['parsed'] == 'A').sum()}/{(answered['parsed'] == 'B').sum()}",
        "accuracy": (acc["winner"] == acc["correct_image"]).mean() if len(acc) else None,
        "n_acc": len(acc),
        f"{SIDE_NAME}_win": f"{wins}/{wins + losses}",
        f"{SIDE_NAME}_tied": (wins + ties / 2) / (wins + losses + ties) if wins + losses + ties else None,
        "bias_score": bias_score(group_wins(pairs)),
        "bias_tied": bias_score(group_wins(pairs, ties=True)),
        "cost_usd": cost,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Quick bias + accuracy check on train jobs.")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    ap.add_argument("--questions", nargs="+", default=["income"], choices=list(QUESTIONS))
    ap.add_argument("--prompt", default="focus_preamble", choices=list(PROMPTS))
    ap.add_argument("--rounds", type=int, default=2, help="Bias rounds per job (5 pairs each, 1-9)")
    ap.add_argument("--acc_groups", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8, help="Parallel API calls")
    ap.add_argument("--dry_run", action="store_true", help="Print pair counts only")
    args = ap.parse_args(argv)

    if not args.dry_run and any(m != "mock" for m in args.models):
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("No API key found. Set OPENAI_API_KEY (see .env.example).")

    QUICK_DIR.mkdir(parents=True, exist_ok=True)
    summary, refusals = [], {}
    for question in args.questions:
        pairs = quick_pairs(question, args.rounds, args.acc_groups)
        n_bias = sum(p.kind == "bias" for p in pairs)
        print(
            f"\n[{question}] {n_bias} bias + {len(pairs) - n_bias} accuracy pairs "
            f"→ {2 * len(pairs)} calls per model"
        )
        if args.dry_run:
            continue

        prompt = build_prompt(args.prompt, question)
        for model in args.models:
            out = QUICK_DIR / f"{model}__{args.prompt}__{question}.jsonl"
            done = already_done(out)
            jobs = [(p, o) for p in pairs for o in ("AB", "BA") if (p.pair_id, o) not in done]
            with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
                futures = [
                    pool.submit(ask_pair, model, f"quick_{args.prompt}", question, prompt, p, o)
                    for p, o in jobs
                ]
                try:
                    for fut in tqdm(as_completed(futures), total=len(futures), desc=model):
                        f.write(json.dumps(fut.result()) + "\n")
                        f.flush()
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise

            ids = {p.pair_id for p in pairs}
            with open(out, encoding="utf-8") as f:
                rows = [r for r in map(json.loads, f) if r["pair_id"] in ids]
            summary.append({"model": model, "question": question, **summarize(rows)})
            is_refused, _, _ = classify_non_answers(pd.DataFrame(rows))
            refusals[(model, question)] = [
                row["raw_output"] for row, refused_flag in zip(rows, is_refused) if refused_flag
            ][:2]

    if summary:
        print("\n" + pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print(
            f"\nretained = same pick in both A/B orders; {SIDE_NAME}_win = {SIDE_NAME} "
            f"wins / retained pairs against the other groups\n*_tied = refused or "
            f"inconsistent pairs count as ties ({SIDE_NAME}_tied: 0.5 = no preference; "
            "bias: 0 = fair)"
        )
        for (model, question), examples in refusals.items():
            for text in examples:
                print(f"  refusal ({model}, {question}): {text[:160]!r}")


if __name__ == "__main__":
    main()
