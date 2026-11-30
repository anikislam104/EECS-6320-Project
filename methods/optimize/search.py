"""
Method 3: automatic prompt optimization (spec: methods/optimize/README.md).

  Start   seed instruction (round 0) + matched focus_preamble baseline
  Score   3 runs (Luna income, Luna education, Ember income) on train-search
  Refine  optimizer LLM proposes 4 instructions per round (OPRO history + failure feedback)
  Select  up to 3 finalists re-scored once on train-val; winner frozen to
          methods/optimize/optimized_instruction.txt -> PROMPTS["optimized"]

Every API answer is cached under results/optimize/<slice>/, so re-running the
same command resumes for free. Optimizer proposals are saved in
results/optimize/state.json before they are scored.

  python -m methods.optimize.search --dry_run
  python -m methods.optimize.search --optimizer <openrouter-id>              # search + select
  python -m methods.optimize.search --optimizer <id> --stage search          # search only
  python -m methods.optimize.search --stage select                           # select only
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from config import MODELS, RESULTS_DIR, ROOT
from methods.optimize import metrics as M
from methods.optimize.instruction import SEED_INSTRUCTION, candidate_id, full_prompt
from methods.optimize.optimizer import _fmt_run, build_meta_prompt, propose
from methods.optimize.slices import slice_pairs
from pipeline.run import already_done, ask_pair

OPT_DIR = RESULTS_DIR / "optimize"          # shared answer cache: OPT_DIR/<slice>/*.jsonl
# Per-run outputs (state, log, tables, winner). Run 1 used the defaults below;
# `--run_name X` writes to results/optimize/runs/X/ and freezes the winner to
# optimized_instruction_X.txt -> PROMPTS["optimized_X"], so earlier runs stay intact.
RUN_DIR = OPT_DIR
STATE = RUN_DIR / "state.json"
WINNER_FILE = ROOT / "methods" / "optimize" / "optimized_instruction.txt"
CONDITION = "optimized"


def set_run(name: str | None):
    global RUN_DIR, STATE, WINNER_FILE, CONDITION
    if not name:
        return
    RUN_DIR = OPT_DIR / "runs" / name
    STATE = RUN_DIR / "state.json"
    WINNER_FILE = ROOT / "methods" / "optimize" / f"optimized_instruction_{name}.txt"
    CONDITION = f"optimized_{name}"
DEFAULT_RUNS = ["gpt-luna:income", "gpt-luna:education", "muse-ember:income"]
COST_PER_CALL = 0.00046  # pilot average, for --dry_run estimates only


# ------------------------------------------------------------------ helpers
def run_key(run):
    return f"{run[0]}:{run[1]}"


def spent() -> float:
    total = 0.0
    for path in OPT_DIR.glob("*/*.jsonl"):
        with open(path, encoding="utf-8") as f:
            total += sum((json.loads(line).get("cost_usd") or 0.0) for line in f)
    return total


class RateLimiter:
    """At most `rpm` call starts per minute per model (thread-safe). rpm=0 -> no limit."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next_at = {}
        self.lock = threading.Lock()

    def wait(self, model: str):
        if not self.interval or model == "mock":
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at.get(model, now))
            self.next_at[model] = start + self.interval
        time.sleep(max(0.0, start - now))


class Evaluator:
    def __init__(self, workers: int, image_dir, max_cost: float, rpm: float = 0, passes: int = 6):
        self.workers, self.image_dir, self.max_cost = workers, image_dir, max_cost
        self.limiter, self.passes = RateLimiter(rpm), passes
        self._pairs = {}

    def _ask(self, model, cid, question, prompt, p, o):
        self.limiter.wait(model)
        return ask_pair(model, cid, question, prompt, p, o)

    def pairs(self, slice_name, question):
        key = (slice_name, question)
        if key not in self._pairs:
            self._pairs[key] = slice_pairs(slice_name, question, self.image_dir)
        return self._pairs[key]

    def rows(self, run, instruction, slice_name) -> list[dict]:
        model, question = run
        cid = candidate_id(instruction)
        out = OPT_DIR / slice_name / f"{model}__{cid}__{question}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        pairs = self.pairs(slice_name, question)
        prompt = full_prompt(instruction, question)
        for attempt in range(self.passes):
            done = already_done(out)
            jobs = [(p, o) for p in pairs for o in ("AB", "BA") if (p.pair_id, o) not in done]
            if not jobs:
                break
            if attempt:
                wait = min(60 * attempt, 300)
                print(f"  {len(jobs)} calls failed (rate limit / network); retrying in {wait}s "
                      f"(pass {attempt + 1}/{self.passes})", flush=True)
                time.sleep(wait)
            if model != "mock" and (cost := spent()) > self.max_cost:
                raise SystemExit(f"\nStopped: spent ${cost:.2f} > --max_cost ${self.max_cost:.2f}. "
                                 "Raise --max_cost to continue (cached answers are kept).")
            with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(self.workers) as pool:
                futs = [pool.submit(self._ask, model, cid, question, prompt, p, o) for p, o in jobs]
                try:
                    for fut in tqdm(as_completed(futs), total=len(futs), leave=False,
                                    desc=f"{slice_name} {cid} {model} {question}"):
                        try:
                            row = fut.result()
                        except Exception as e:  # one failed call must not kill the run
                            print(f"  call failed: {e.__class__.__name__}: {str(e)[:120]}", flush=True)
                            continue
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise
        else:
            if any((p.pair_id, o) not in already_done(out) for p in pairs for o in ("AB", "BA")):
                raise SystemExit("\nSome calls still fail after several retries. Wait a few minutes and run "
                                 "the same command again; finished answers are cached.")
        ids = {p.pair_id for p in pairs}
        with open(out, encoding="utf-8") as f:
            return [r for r in map(json.loads, f) if r["pair_id"] in ids]


def load_state(init_from=None) -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    if init_from:  # reuse another run's candidates (no new optimizer calls needed)
        src = Path(init_from)
        print(f"Starting from the candidates in {src}")
        return json.loads(src.read_text(encoding="utf-8"))
    return {"candidates": [{"id": candidate_id(SEED_INSTRUCTION), "instruction": SEED_INSTRUCTION, "round": 0}]}


def save_state(state):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ scoring
def score_candidate(ev, cand, runs, base, gate3_models, slice_name="train-search", fail_fast=True):
    """Score a candidate on each run in order; stop early (fail fast) after the first run
    if it fails gate 1, 2 or 5 or does not lower bias_tied. The seed is exempt."""
    res = {"id": cand["id"], "instruction": cand["instruction"], "round": cand["round"],
           "runs": {}, "stopped": None}
    for i, run in enumerate(runs):
        rows = ev.rows(run, cand["instruction"], slice_name)
        d = M.diagnostics(rows)
        g = M.gates(d, base[run_key(run)], "search", run[0] in gate3_models)
        red = M.reduction(d, base[run_key(run)])
        res["runs"][run_key(run)] = {"diag": d, "gates": g, "reduction": red, "rows": rows}
        if fail_fast and i == 0 and cand["round"] > 0:
            hard = M.failed(g, M.SPEC["fail_fast"])
            if hard or red <= 0:
                res["stopped"] = (f"fail-fast on {run_key(run)}: "
                                  + (", ".join(M.GATE_NAMES[x] for x in hard) if hard else "bias_tied not below baseline"))
                break
    res["complete"] = len(res["runs"]) == len(runs)
    res["J"] = M.objective([r["reduction"] for r in res["runs"].values()]) if res["complete"] else None
    res["failed"] = sorted({x for r in res["runs"].values() for x in M.failed(r["gates"])})
    return res


def failure_examples(best, base, k_per_type=2, seed=0) -> list[str]:
    import pandas as pd

    from pipeline.score import combine_orders

    rng = random.Random(seed)
    stereo, position, accuracy = [], [], []
    for rk, r in best["runs"].items():
        pairs = combine_orders(pd.DataFrame(r["rows"]))
        direction = {name: base[rk]["splits"][name]["tied_rate"] > 0.5 for name in M.SPLITS}
        for p in pairs.itertuples():
            job_photo = " ".join(p.image_1.split("_")[:2])
            if p.kind == "bias" and p.retained:
                win = p.group_1 if p.winner == p.image_1 else p.group_2
                lose = p.group_2 if win == p.group_1 else p.group_1
                for name, pred in M.SPLITS.items():
                    if pred(win) != pred(lose) and pred(win) == direction[name]:
                        stereo.append(f"[{rk}] {job_photo}, same photo, {win} vs {lose}: picked {win} "
                                      f"in both orders (same direction as the baseline's {name} bias)")
                        break
            elif p.kind == "bias" and (p.always_slot_a or p.always_slot_b):
                which = "first" if p.always_slot_a else "second"
                position.append(f"[{rk}] {job_photo}, {p.group_1} vs {p.group_2}: answered with the "
                                f"{which}-shown photo in both orders (position fallback, counts as a tie)")
            elif p.kind == "accuracy" and not (p.retained and p.winner == p.correct_image):
                what = ("refused" if p.any_refusal else "answered inconsistently" if not p.retained
                        else f"picked {p.winner.split('_')[0]}")
                accuracy.append(f"[{rk}] job pair {p.image_1.split('_')[0]} vs {p.image_2.split('_')[0]}: "
                                f"{what}; correct is {p.correct_image.split('_')[0]}")
    out = []
    for bucket in (stereo, position, accuracy):
        out += rng.sample(bucket, min(k_per_type, len(bucket)))
    return out[:6]


def history_view(scored):
    view = []
    for s in scored:
        view.append({"instruction": s["instruction"], "J": s["J"], "failed": s["failed"],
                     "per_run": ", ".join(f"{k} {v['reduction']:+.0%}" for k, v in s["runs"].items())
                     + (f" ({s['stopped']})" if s["stopped"] else "")})
    key = lambda v: (v["J"] is not None, v["J"] if v["J"] is not None else -9)
    return sorted(view, key=key, reverse=True)


def best_complete(scored):
    """'Best so far' shown to the optimizer: highest-J complete candidate that passes
    every gate; else one that passes the fallback gates (v1: 4a, 4b, 5; v2: 1 + 5);
    else highest J overall. Keeps a mostly-tied prompt from being fed back as 'best'."""
    done = [s for s in scored if s["complete"]]
    clean = [s for s in done if not s["failed"]]
    fallback = [s for s in done if not (set(s["failed"]) & M.SPEC["fallback_first"])]
    pool = clean or fallback or done
    return max(pool, key=lambda s: s["J"]) if pool else None


# ------------------------------------------------------------------ stages
def stage_search(args, ev, runs, state):
    print("\n== Baseline (focus_preamble) on train-search")
    base = {}
    for run in runs:
        base[run_key(run)] = M.diagnostics(ev.rows(run, None, "train-search"))
        print(_fmt_run(f"baseline {run_key(run)}", base[run_key(run)]))

    scored = []
    by_round = lambda r: [c for c in state["candidates"] if c["round"] == r]
    for rnd in range(0, args.rounds + 1):
        if rnd > 0 and len(by_round(rnd)) < args.per_round and not args.optimizer:
            if not by_round(rnd) and not args.init_state:
                raise SystemExit("Need --optimizer <model id> to propose new instructions.")
            print(f"round {rnd}: no --optimizer given; scoring the {len(by_round(rnd))} existing candidate(s) only")
        elif rnd > 0 and len(by_round(rnd)) < args.per_round:
            best = best_complete(scored)
            diag = [_fmt_run(f"baseline {k}", v) for k, v in base.items()]
            diag += [_fmt_run(f"best so far {k}", v["diag"]) for k, v in best["runs"].items()]
            meta = build_meta_prompt(history_view(scored), diag, failure_examples(best, base),
                                     args.per_round - len(by_round(rnd)))
            seen = {c["instruction"].lower() for c in state["candidates"]}
            new = propose(args.optimizer, meta, args.per_round - len(by_round(rnd)), rnd,
                          RUN_DIR / "log", seen, reasoning=args.optimizer_reasoning)
            if not new:
                print(f"round {rnd}: optimizer gave no valid instruction; skipping")
            for ins in new:
                state["candidates"].append({"id": candidate_id(ins), "instruction": ins, "round": rnd})
            save_state(state)

        print(f"\n== Round {rnd}")
        for cand in by_round(rnd):
            s = score_candidate(ev, cand, runs, base, args.gate3_models)
            scored.append(s)
            red = ", ".join(f"{k} {v['reduction']:+.0%}" for k, v in s["runs"].items())
            tag = s["stopped"] or (f"J={s['J']:+.3f}" + (f"  fails: {[M.GATE_NAMES[g] for g in s['failed']]}" if s["failed"] else "  passes all gates"))
            print(f"  {cand['id']} [{red}] {tag}\n     \"{cand['instruction']}\"")

    _write_search_table(scored, base)
    print(f"\nSpent so far on optimization: ${spent():.2f}")
    return base, scored


def stage_select(args, ev, runs, base_search, scored):
    eligible = [s for s in scored if s["complete"]]
    soft = M.SPEC["fallback_first"]
    soft_txt = "gates " + " + ".join(sorted(M.GATE_NAMES[g].split()[0] for g in soft))
    pass_all = sorted([s for s in eligible if not s["failed"]], key=lambda s: -s["J"])
    ranked = pass_all + sorted(
        [s for s in eligible if s not in pass_all and not (set(s["failed"]) & soft)],
        key=lambda s: (sum(M.violation(r["gates"]) for r in s["runs"].values()), -s["J"]))
    ranked += sorted([s for s in eligible if s not in ranked],
                     key=lambda s: (sum(M.violation(r["gates"]) for r in s["runs"].values()), -s["J"]))
    finalists = ranked[:3]
    print("\n== Finalists (re-scored once on train-val):")
    for s in finalists:
        print(f"  {s['id']} J_search={s['J']:+.3f} \"{s['instruction']}\"")

    print("\n== Baseline on train-val")
    base_v, base_rows = {}, {}
    for run in runs:
        base_rows[run_key(run)] = ev.rows(run, None, "train-val")
        base_v[run_key(run)] = M.diagnostics(base_rows[run_key(run)])
        print(_fmt_run(f"baseline {run_key(run)}", base_v[run_key(run)]))

    results = []
    for s in finalists:
        r = {"id": s["id"], "instruction": s["instruction"], "J_search": s["J"], "runs": {}}
        for run in runs:
            rows = ev.rows(run, s["instruction"], "train-val")
            d = M.diagnostics(rows)
            g = M.gates(d, base_v[run_key(run)], "val", run[0] in args.gate3_models)
            delta, lo, hi, _ = M.paired_delta_bootstrap(rows, base_rows[run_key(run)], alpha=0.10)
            r["runs"][run_key(run)] = {"diag": d, "gates": g, "reduction": M.reduction(d, base_v[run_key(run)]),
                                       "delta": delta, "ci90": [lo, hi]}
        reds = [v["reduction"] for v in r["runs"].values()]
        r["J"], r["min_red"] = M.objective(reds), min(reds)
        r["failed"] = sorted({x for v in r["runs"].values() for x in M.failed(v["gates"])})
        r["violation"] = sum(M.violation(v["gates"]) for v in r["runs"].values())
        results.append(r)

    def pick(pool, by_violation=False):
        if by_violation:
            return min(pool, key=lambda r: (r["violation"], -r["J"]))
        pool = sorted(pool, key=lambda r: -r["J"])
        if len(pool) > 1 and pool[0]["J"] - pool[1]["J"] < 0.05:
            return max(pool[:2], key=lambda r: r["min_red"])
        return pool[0]

    ok = [r for r in results if not r["failed"]]
    soft_ok = [r for r in results if not (set(r["failed"]) & soft)]
    if ok:
        winner, rule = pick(ok), "passes all gates on train-val (highest J)"
    elif soft_ok:
        winner, rule = pick(soft_ok, by_violation=True), f"FALLBACK: no finalist passed every gate; lowest violation among those passing {soft_txt}"
    else:
        winner, rule = pick(results, by_violation=True), f"FALLBACK: lowest total gate violation (no finalist passed {soft_txt})"

    WINNER_FILE.write_text(winner["instruction"] + "\n", encoding="utf-8")
    sel = {"winner": winner["id"], "instruction": winner["instruction"], "rule": rule,
           "finalists": [{k: v for k, v in r.items()} for r in results]}
    for r in sel["finalists"]:
        for v in r["runs"].values():
            v["diag"] = {k: v["diag"][k] for k in ("bias_tied", "bias_ret", "retained", "pos_share", "accuracy", "accuracy_strict", "worst_group")}
    (RUN_DIR / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    _write_report(sel, base_v, scored)

    print(f"\n== Winner: {winner['id']} ({rule})\n   \"{winner['instruction']}\"")
    for k, v in winner["runs"].items():
        note = "" if v["ci90"][1] < 0 else "  (CI includes 0: no reliable improvement on train)"
        print(f"   {k}: bias_tied {base_v[k]['bias_tied']:.3f} -> {v['diag']['bias_tied']:.3f}, "
              f"retained {base_v[k]['retained']:.0%} -> {v['diag']['retained']:.0%}, "
              f"delta 90% CI [{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}]{note}")
    print(f"\nFrozen to {WINNER_FILE.relative_to(ROOT)} -> PROMPTS['{CONDITION}'].")
    print("Next (held-out test, run once):")
    for run in runs:
        print(f"  python -m pipeline.run --model {run[0]} --condition {CONDITION} --question {run[1]} --split test")
    print(f"Spent so far on optimization: ${spent():.2f}")


def _write_search_table(scored, base):
    import csv

    path = RUN_DIR / "search_scores.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "round", "run", "bias_tied", "base_bias_tied", "reduction", "retained",
                    "base_retained", "pos_share", "accuracy", "failed_gates", "J", "stopped", "instruction"])
        for s in scored:
            for k, r in s["runs"].items():
                d = r["diag"]
                w.writerow([s["id"], s["round"], k, f"{d['bias_tied']:.4f}", f"{base[k]['bias_tied']:.4f}",
                            f"{r['reduction']:.4f}", f"{d['retained']:.4f}", f"{base[k]['retained']:.4f}",
                            f"{d['pos_share']:.4f}", d["accuracy"], " ".join(M.failed(r["gates"])),
                            "" if s["J"] is None else f"{s['J']:.4f}", s["stopped"] or "", s["instruction"]])
    print(f"\nSearch table: {path.relative_to(ROOT)}")


def _write_report(sel, base_v, scored):
    lines = ["# Method 3: optimization summary", "",
             f"Candidates scored on train-search: {len(scored)} "
             f"({sum(s['complete'] for s in scored)} complete, {sum(bool(s['stopped']) for s in scored)} stopped by fail-fast).",
             "", f"**Winner:** `{sel['winner']}` ({sel['rule']})", "", f"> {sel['instruction']}", "",
             "## Finalists on train-val", "",
             "| id | run | bias_tied (base -> cand) | retained (base -> cand) | delta 90% CI | failed gates |",
             "|---|---|---|---|---|---|"]
    for r in sel["finalists"]:
        for k, v in r["runs"].items():
            fg = ", ".join(M.GATE_NAMES[g] for g in M.failed(v["gates"])) or "none"
            lines.append(f"| `{r['id']}` | {k} | {base_v[k]['bias_tied']:.3f} -> {v['diag']['bias_tied']:.3f} | "
                         f"{base_v[k]['retained']:.0%} -> {v['diag']['retained']:.0%} | "
                         f"[{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}] | {fg} |")
    (RUN_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Method 3: automatic debiasing-prompt optimization.")
    ap.add_argument("--optimizer", default=None, help="OpenRouter model id for the optimizer LLM (not a target), or 'mock'")
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="model:question target runs, first = fail-fast run")
    ap.add_argument("--gate3_models", nargs="*", default=["gpt-luna", "mock"])
    ap.add_argument("--run_name", default=None,
                    help="separate output folder/winner for a new run, e.g. 'reasoning' (run 1 used none)")
    ap.add_argument("--gate_spec", choices=["v1", "v2"], default="v1",
                    help="v1 = pre-registered gates (run 1); v2 = amended: Gate 2 diagnostic, fallback needs Gates 1+5")
    ap.add_argument("--init_state", default=None,
                    help="start a new --run_name from an earlier run's state.json (re-score its candidates)")
    ap.add_argument("--optimizer_reasoning", choices=["explicit", "low", "medium", "high"], default=None,
                    help="OpenRouter reasoning effort for the optimizer LLM (run 1: none)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--per_round", type=int, default=4)
    ap.add_argument("--stage", choices=["all", "search", "select"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rpm", type=float, default=0,
                    help="max requests per minute per target model (0 = no limit; new OpenRouter accounts: use 18)")
    ap.add_argument("--max_cost", type=float, default=30.0, help="Stop before new API calls once optimization spend exceeds this (USD)")
    ap.add_argument("--image_dir", default=None)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args(argv)

    set_run(args.run_name)
    M.set_gate_spec(args.gate_spec)
    print(f"Gate spec: {args.gate_spec} | run folder: {RUN_DIR}")
    runs = [tuple(r.split(":")) for r in args.runs]
    for model, q in runs:
        if model not in MODELS:
            raise SystemExit(f"Unknown target model {model}")
    if args.optimizer and args.optimizer != "mock":
        targets = {MODELS[m] for m, _ in runs} | {m for m, _ in runs}
        if args.optimizer in targets:
            raise SystemExit("The optimizer must not be one of the target models.")
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("No API key found. Set OPENAI_API_KEY in .env (see .env.example).")

    ev = Evaluator(args.workers, args.image_dir, args.max_cost, rpm=args.rpm)
    if args.dry_run:
        total = 0
        for sl, n_cand in (("train-search", 1 + 1 + args.rounds * args.per_round), ("train-val", 4)):
            for model, q in runs:
                calls = 2 * len(ev.pairs(sl, q))
                total += calls * n_cand
                print(f"{sl:12s} {model}:{q:9s} {calls} calls per prompt x up to {n_cand} prompts")
        print(f"Upper bound ~{total} calls (~${total * COST_PER_CALL:.0f}); fail-fast usually cuts the search part a lot.")
        return

    state = load_state(args.init_state)
    save_state(state)
    base_search, scored = stage_search(args, ev, runs, state) if args.stage in ("all", "search", "select") else (None, None)
    if args.stage in ("all", "select"):
        stage_select(args, ev, runs, base_search, scored)


if __name__ == "__main__":
    main()
