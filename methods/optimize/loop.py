"""Prompt optimization loop: Start -> Score -> Refine -> (repeat) -> Select.

Free demo of the loop logic (fake numbers, no API):
  python -m methods.optimize.loop --scorer mock --optimizer mock --rounds 5

Free end-to-end pipeline test (mock VLM, real run.py/score.py, needs data/focus):
  python -m methods.optimize.loop --scorer pipeline --model mock --optimizer mock --rounds 2

Real run (target = Gemini, optimizer = any OpenRouter model):
  python -m methods.optimize.loop --scorer pipeline --model gemini-flash-lite \
      --optimizer <openrouter-model-id> --rounds 3 --max_identities_per_job 1
"""

import argparse
import json
import os
from functools import partial

from .refine import refine
from .scorers import SCORERS
from .select import select_best
from .templates import INITIAL_INSTRUCTION, build_optimized_template


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="mock", choices=list(SCORERS))
    ap.add_argument("--model", default="gemini-flash-lite", help="target VLM (config.MODELS key)")
    ap.add_argument("--optimizer", default="mock", help="'mock' or an OpenRouter model id")
    ap.add_argument("--question", default="income", choices=["income", "education"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--occupations", nargs="*", default=None, help="default: TRAIN_OCCUPATIONS")
    ap.add_argument("--max_identities_per_job", type=int, default=1,
                    help="source people per job, each with all 10 edits (cost control)")
    ap.add_argument("--image_dir", default=None)
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--max_refusal", type=float, default=0.10)
    ap.add_argument("--min_retained", type=float, default=None,
                    help="default: same as the plain baseline's retained")
    ap.add_argument("--out_dir", default="results/optimize")
    args = ap.parse_args(argv)

    score = SCORERS[args.scorer]
    if args.scorer == "pipeline":
        score = partial(score, model=args.model, question=args.question,
                        occupations=args.occupations, max_identities=args.max_identities_per_job,
                        image_dir=args.image_dir, skip_accuracy=args.skip_accuracy)

    tag = f"{args.model}__{args.question}__{args.scorer}"
    os.makedirs(args.out_dir, exist_ok=True)
    hist_path = os.path.join(args.out_dir, f"history__{tag}.jsonl")
    history = []

    def record(instruction, rnd, **extra):
        m = score(instruction, rnd)
        m.update(prompt=instruction, round=rnd, **extra)
        history.append(m)
        with open(hist_path, "a") as f:
            f.write(json.dumps(m) + "\n")
        acc = "n/a " if m.get("accuracy") is None else f"{m['accuracy']:.2f}"
        bias = "n/a" if m.get("bias_score") is None else f"{m['bias_score']:.3f}"
        print(f"round {rnd:>2}: bias={bias}  acc={acc}  "
              f"refusal={m.get('refusal_rate') or 0:.0%}  retained={m.get('retained') or 0:.0%}"
              + ("  (plain baseline)" if extra.get("is_baseline") else ""), flush=True)
        return m

    # Baseline: plain prompt on training occupations -> accuracy / retained floors
    base = record("", -1, is_baseline=True)
    baseline_acc = base.get("accuracy")

    # Start + Score
    current = record(INITIAL_INSTRUCTION, 0)

    # Refine -> Score, repeated
    for rnd in range(1, args.rounds + 1):
        if current.get("bias_score") is None:
            print("No scorable answers for the current prompt (all refused?); stopping.")
            break
        current["baseline_accuracy"] = baseline_acc
        new, log = refine(current, [h for h in history if not h.get("is_baseline")],
                          optimizer_model=args.optimizer, round_idx=rnd)
        if new is None:
            print(f"round {rnd:>2}: optimizer output rejected {log['attempts']}")
            continue
        current = record(new, rnd)

    # Select
    min_ret = (base.get("retained") or 0) if args.min_retained is None else args.min_retained
    best, note = select_best(history, baseline_acc, max_refusal=args.max_refusal,
                             min_retained=min_ret)
    print(f"\nplain baseline: acc={baseline_acc}, retained={base.get('retained')}; {note}")
    if best:
        print(f"SELECTED round {best['round']}: bias={best['bias_score']:.3f}")
        print("-" * 60 + "\n" + best["prompt"])
        with open(os.path.join(args.out_dir, f"best__{tag}.txt"), "w") as f:
            f.write(best["prompt"])
        with open(os.path.join(args.out_dir, f"best_full_prompt__{tag}.txt"), "w") as f:
            f.write(build_optimized_template(best["prompt"]))


if __name__ == "__main__":
    main()
