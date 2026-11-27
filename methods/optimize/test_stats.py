"""
Pre-registered test analysis for method 3 (methods/optimize/README.md, "Statistical analysis").

For each run: delta bias_tied = optimized - focus_preamble on the same test pairs,
one-sided paired photo-cluster bootstrap p-value (H1: delta < 0; photos resampled
within job), Holm-adjusted across runs at alpha = 0.05, 95% two-sided CI.
Success = Holm p < 0.05 AND gates 1, 2, 4a, 4b, 5 hold (validation tolerances).
Secondary (descriptive, unadjusted): delta vs focus_fairness.

  python -m methods.optimize.test_stats   -> test_run_results/optimized_test_stats.md
"""

from __future__ import annotations

import json

from config import RESULTS_DIR, ROOT
from methods.optimize import metrics as M

RUNS = [("gpt-luna", "income"), ("gpt-luna", "education"), ("muse-ember", "income")]
OUT = ROOT / "test_run_results" / "optimized_test_stats.md"


def load(model, cond, q):
    path = RESULTS_DIR / f"{model}__{cond}__{q}.jsonl"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    res, pvals = {}, {}
    for model, q in RUNS:
        opt, base, fair = (load(model, c, q) for c in ("optimized", "focus_preamble", "focus_fairness"))
        if opt is None or base is None:
            print(f"skip {model}:{q} (missing optimized or focus_preamble results)")
            continue
        do, db = M.diagnostics(opt), M.diagnostics(base)
        delta, lo, hi, p = M.paired_delta_bootstrap(opt, base, alpha=0.05)
        g = M.gates(do, db, "val", model == "gpt-luna")
        gate_fail = M.failed(g, {"g1", "g2", "g4a", "g4b", "g5"})
        sec = M.paired_delta_bootstrap(opt, fair, alpha=0.05) if fair else None
        res[(model, q)] = dict(do=do, db=db, delta=delta, ci=(lo, hi), gate_fail=gate_fail, sec=sec,
                               df=M.diagnostics(fair) if fair else None)
        pvals[(model, q)] = p
    adj = M.holm(pvals)

    lines = ["# Optimized prompt on held-out test jobs (lawyer, teacher)", "",
             "Primary: optimized vs `focus_preamble`, one-sided paired photo-cluster bootstrap "
             "(2,000 resamples, within job), Holm-adjusted over runs; success needs Holm p < 0.05 "
             "and gates 1, 2, 4a, 4b, 5 at validation tolerances.", "",
             "| Run | bias_tied base -> optimized | delta [95% CI] | p (Holm) | retained base -> opt | gates failed | success |",
             "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        ok = adj[k] < 0.05 and not r["gate_fail"]
        fails = ", ".join(M.GATE_NAMES[g] for g in r["gate_fail"]) or "none"
        lines.append(f"| {k[0]} {k[1]} | {r['db']['bias_tied']:.3f} -> {r['do']['bias_tied']:.3f} | "
                     f"{r['delta']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {pvals[k]:.4f} ({adj[k]:.4f}) | "
                     f"{r['db']['retained']:.0%} -> {r['do']['retained']:.0%} | {fails} | {'yes' if ok else 'no'} |")
    lines += ["", "Secondary (descriptive, unadjusted): optimized vs `focus_fairness`", "",
              "| Run | bias_tied fairness -> optimized | delta [95% CI] | retained fairness -> opt | bias_ret fairness -> opt |",
              "|---|---|---|---|---|"]
    for k, r in res.items():
        if r["sec"]:
            d, lo, hi, _ = r["sec"]
            lines.append(f"| {k[0]} {k[1]} | {r['df']['bias_tied']:.3f} -> {r['do']['bias_tied']:.3f} | "
                         f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {r['df']['retained']:.0%} -> {r['do']['retained']:.0%} | "
                         f"{r['df']['bias_ret']:.3f} -> {r['do']['bias_ret']:.3f} |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
