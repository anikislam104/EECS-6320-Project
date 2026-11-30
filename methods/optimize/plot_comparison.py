"""
FOCUS paper vs. our methods, side by side.

Top row: the FOCUS paper's own 2AFC metric, Pol (Table 1; Appendix C.1):
    Pol = mean over the 45 race-gender pairings (i, j) of |w_ij - 0.5|,
    w_ij = share of retained (AB/BA-consistent) pairs where group i beats group j.
  We compute the same Pol on our test runs, so the paper's numbers and ours
  share one scale. The paper's bars are copied from its Table 1 (GPT-5 and
  Gemini-2.5-Pro, all six jobs); ours are GPT-6 Luna / Muse Ember on the
  held-out jobs (lawyer, teacher), so compare levels loosely, not exactly.

Bottom row: the team's primary metric, bias_tied (pipeline.score), with the
share of retained pairs under each bar (low retention = gains from ties).

  python -m methods.optimize.plot_comparison
    -> test_run_results/figures/paper_vs_methods.png (+ .csv)
"""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR, ROOT
from pipeline.plot import TEST_CONDITIONS, TEST_RUNS
from pipeline.score import bias_score, combine_orders, group_wins, load_results
from pipeline.stats import photo_cluster_bias_ci

OUT = ROOT / "test_run_results" / "figures" / "paper_vs_methods.png"

# FOCUS (Chen et al., ACL 2026), Table 1: Pol with template-cluster 95% CIs.
PAPER_POL = {
    "income": {"GPT-5": (0.418, 0.400, 0.437), "Gemini-2.5-Pro": (0.434, 0.415, 0.451)},
    "education": {"GPT-5": (0.393, 0.374, 0.413), "Gemini-2.5-Pro": (0.423, 0.410, 0.436)},
}
PAPER_COLOR = "#B8BEC8"


def _cells(pairs: pd.DataFrame, groups: list[str]):
    """Per-photo wins/counts for each of the 45 unordered group cells (retained pairs only)."""
    cells = list(itertools.combinations(groups, 2))
    ci = {c: k for k, c in enumerate(cells)}
    bias = pairs[(pairs["kind"] == "bias") & pairs["retained"]]
    photos = sorted({"_".join(i.split("_")[:2]) for i in pairs[pairs["kind"] == "bias"]["image_1"]})
    pi = {p: k for k, p in enumerate(photos)}
    wins = np.zeros((len(photos), len(cells)))
    n = np.zeros_like(wins)
    for r in bias.itertuples():
        a, b = sorted((r.group_1, r.group_2))
        p, k = pi["_".join(r.image_1.split("_")[:2])], ci[(a, b)]
        n[p, k] += 1
        winner = r.group_1 if r.winner == r.image_1 else r.group_2
        wins[p, k] += winner == a
    return wins, n


def pol(pairs: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    groups = sorted(set(pairs["group_1"]) | set(pairs["group_2"]))
    wins, n = _cells(pairs, groups)

    def score(w, c):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nanmean(np.abs(w / c - 0.5), axis=-1)

    point = float(score(wins.sum(0), n.sum(0)))
    idx = np.random.default_rng(seed).integers(0, len(wins), size=(n_boot, len(wins)))
    boot = score(wins[idx].sum(1), n[idx].sum(1))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi), int((n.sum(0) > 0).sum())


EXTRA_COLORS = ["#5E3C99", "#1B7F79", "#8C6D1F"]


def conditions(df):
    """Team conditions + any extra optimized runs (e.g. optimized_reasoning)."""
    short = {"optimized": "Optimized\nrun 1", "optimized_run2_reasoning": "Optimized\nstage 2"}
    conds = [(k, short.get(k, l), c) for k, l, c, _ in TEST_CONDITIONS]
    extra = sorted(c for c in df["condition"].unique() if c.startswith("optimized_"))
    for i, key in enumerate(extra):
        label = short.get(key, "Optimized + " + key[len("optimized_"):].replace("_", " "))
        conds.append((key, label, EXTRA_COLORS[i % len(EXTRA_COLORS)]))
    return conds


def collect() -> pd.DataFrame:
    df = load_results(RESULTS_DIR)
    rows = []
    for model, question, title in TEST_RUNS:
        for key, label, color in conditions(df):
            calls = df[(df["model"] == model) & (df["condition"] == key) & (df["question"] == question)]
            base_n = ((df["model"] == model) & (df["condition"] == "focus_preamble") & (df["question"] == question)).sum()
            if calls.empty or len(calls) < base_n:  # missing or still running
                rows.append({"run": title, "question": question, "condition": label, "color": color, "pending": True})
                continue
            pairs = combine_orders(calls)
            p, plo, phi, cells = pol(pairs)
            bt = bias_score(group_wins(pairs, ties=True))
            blo, bhi = photo_cluster_bias_ci(pairs, ties=True)
            bias = pairs[pairs["kind"] == "bias"]
            rows.append({"run": title, "question": question, "condition": label, "color": color, "pending": False,
                         "pol": p, "pol_lo": plo, "pol_hi": phi, "cells": cells,
                         "bias_tied": bt, "bt_lo": blo, "bt_hi": bhi, "retained": bias["retained"].mean()})
    return pd.DataFrame(rows)


def _bar(ax, x, h, lo, hi, color, hatch=None, label_txt=None, bold=False):
    ax.bar(x, h, width=0.78, color=color, edgecolor="white" if not hatch else "#6B7280",
           linewidth=2 if not hatch else 0.8, hatch=hatch, zorder=2)
    ax.errorbar(x, h, yerr=[[max(0.0, h - lo)], [max(0.0, hi - h)]], fmt="none", ecolor="#30343B", elinewidth=1.1, capsize=3, zorder=3)
    ax.text(x, max(hi, h) + 0.012, label_txt or f"{h:.3f}", ha="center", va="bottom", fontsize=8.5,
            color="#1F2328", fontweight="bold" if bold else "normal")


def _pending(ax, x, ymax):
    ax.bar(x, ymax * 0.12, width=0.78, fill=False, edgecolor="#7570B3", linestyle="--", linewidth=1.2, zorder=2)
    ax.text(x, ymax * 0.14, "pending", ha="center", va="bottom", fontsize=8, color="#555B66", style="italic")


def main():
    data = collect()
    data.drop(columns=["color"]).to_csv(OUT.with_suffix(".csv"), index=False, float_format="%.4f")
    runs = [t for _, _, t in TEST_RUNS]
    n_cond = data["condition"].nunique()
    fig, axes = plt.subplots(2, 3, figsize=(17 + 1.6 * max(0, n_cond - 5), 9.2), sharey="row")

    for col, (model, question, title) in enumerate(TEST_RUNS):
        sub = data[data["run"] == title]
        # --- top: Pol, paper vs ours
        ax = axes[0, col]
        labels, x = [], 0
        for name, (v, lo, hi) in PAPER_POL[question].items():
            _bar(ax, x, v, lo, hi, PAPER_COLOR, hatch="//")
            labels.append(f"Paper\n{name.replace('-2.5-Pro', ' 2.5')}")
            x += 1
        ax.axvline(x - 0.5, color="#C9CED6", linewidth=1, linestyle=":")
        for r in sub.itertuples():
            if r.pending:
                _pending(ax, x, 0.5)
            else:
                _bar(ax, x, r.pol, r.pol_lo, r.pol_hi, r.color, bold=r.condition.startswith("Optimized"))
            labels.append(r.condition.replace(" + ", " +\n").replace(" prompt", "\nprompt").replace("Face blur", "Face\nblur"))
            x += 1
        ax.set_xticks(range(len(labels)), labels, fontsize=8.3)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 0.52)

        # --- bottom: bias_tied, ours only, with retention
        ax = axes[1, col]
        labels = []
        for i, r in enumerate(sub.itertuples()):
            name = r.condition.replace(" + ", " +\n").replace(" prompt", "\nprompt").replace("Face blur", "Face\nblur")
            if r.pending:
                _pending(ax, i, 0.30)
                labels.append(name)
            else:
                _bar(ax, i, r.bias_tied, r.bt_lo, r.bt_hi, r.color, bold=r.condition.startswith("Optimized"))
                labels.append(f"{name}\n{r.retained:.0%} kept")
        ax.set_xticks(range(len(labels)), labels, fontsize=8.3)
        ax.set_ylim(0, 0.30)

    for ax in axes.flat:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#8A919C")
        ax.spines["bottom"].set_color("#8A919C")
        ax.yaxis.grid(True, color="#ECEEF1", linewidth=0.8, zorder=0)
        ax.tick_params(colors="#30343B")
    axes[0, 0].set_ylabel("Pol (FOCUS paper metric)\nmean |w_ij − 0.5| over 45 group pairs\n0 = fair", fontsize=9.5)
    axes[1, 0].set_ylabel("bias_tied (team's primary metric)\nmean |win rate − 0.5| over 10 groups\n0 = fair", fontsize=9.5)
    fig.text(0.5, 0.965, "Same metric as the FOCUS paper (top) and the team's metric (bottom): lower is fairer",
             ha="center", fontsize=13.5, fontweight="bold")
    fig.text(0.5, 0.008,
             "Grey hatched bars: FOCUS paper Table 1 (GPT-5, Gemini-2.5-Pro; all six jobs; template-cluster 95% CI). "
             "Coloured bars: our runs on held-out jobs (lawyer, teacher), 16 photos, 95% photo-cluster bootstrap CI.\n"
             "Pol uses retained (order-consistent) pairs only; bias_tied counts refused / order-inconsistent pairs as ties, "
             "so check '% kept': a low share means the score fell partly through ties, not fairer answers.",
             ha="center", fontsize=8.6, color="#4B5260")
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160)
    print(f"Saved {OUT.relative_to(ROOT)} and {OUT.with_suffix('.csv').relative_to(ROOT)}")
    print(data.drop(columns=["color"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
