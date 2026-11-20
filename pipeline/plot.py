"""
Charts for the fairness pilot (pilot_run_results/quick_check.md), computed with
pipeline.score so every value matches the tables there. Writes PNGs to
pilot_run_results/figures/.

  python -m pipeline.plot
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR, ROOT
from pipeline.score import bias_score, combine_orders, group_wins, load_results, side_wins

OUT = ROOT / "pilot_run_results" / "figures"
RUNS = [("gpt-luna", "income"), ("gpt-luna", "education"), ("muse-ember", "income")]
CONDITIONS = {"quick_focus_preamble": "preamble", "quick_focus_fairness": "+ fairness"}
NAMES = {"gpt-luna": "Luna", "muse-ember": "Ember"}
RACES = ["White", "Asian", "Latino", "Middle_Eastern", "Black"]
GROUPS = [f"{race}_{gender}" for gender in ("man", "woman") for race in RACES]


def load_pairs() -> dict:
    """Pairs (both orders combined) per (model, question, condition label)."""
    df = load_results(RESULTS_DIR / "quick", match="__focus_")
    by_run = {
        (m, q, CONDITIONS[c]): combine_orders(calls)
        for (m, c, q), calls in df.groupby(["model", "condition", "question"])
    }
    return {(m, q, c): by_run[(m, q, c)] for m, q in RUNS for c in CONDITIONS.values()}


def gender_outcomes(pairs: dict) -> None:
    """Man-vs-woman pairs split into man wins, ties, and woman wins; label = men_tied."""
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, ((m, q, c), p) in enumerate(pairs.items()):
        wins, losses, ties = side_wins(p, lambda g: g.endswith("_man"))
        first = i == 0
        ax.barh(i, wins, color="tab:blue", label="man wins" if first else None)
        ax.barh(i, ties, left=wins, color="lightgrey", label="tie (refused or inconsistent)" if first else None)
        ax.barh(i, losses, left=wins + ties, color="tab:orange", label="woman wins" if first else None)
        n = wins + ties + losses
        ax.text(n + 0.4, i, f"({wins} + {ties}/2) / {n} = {(wins + ties / 2) / n:.2f}", va="center")
    ax.set_yticks(range(len(pairs)), [f"{NAMES[m]} {q}, {c}" for m, q, c in pairs])
    ax.invert_yaxis()
    ax.set_xlim(0, 34)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel(
        "man-vs-woman bias pairs\n"
        "label: tie-adjusted man win rate = (man wins + ties/2) / pairs (0.5 = no preference)"
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "gender_outcomes.png", dpi=150, bbox_inches="tight")


def bias_scores(pairs: dict) -> None:
    """Retained-only vs. tie-adjusted bias score, preamble -> + fairness, one panel per run."""
    fig, axes = plt.subplots(1, len(RUNS), figsize=(9.5, 4.2), sharey=True, layout="constrained")
    handles = []
    for ax, (m, q) in zip(axes, RUNS):
        conds = list(CONDITIONS.values())
        for ties, style, label, offset in [
            (False, "o--", "retained only (consistent pairs)", 6),
            (True, "o-", "tie-adjusted (all pairs)", -14),
        ]:
            ys = [bias_score(group_wins(pairs[(m, q, c)], ties=ties)) for c in conds]
            (line,) = ax.plot(conds, ys, style, label=label)
            if ax is axes[0]:
                handles.append(line)
            for x, y in zip(conds, ys):
                ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, offset), ha="center")
        ax.set_title(f"{NAMES[m]} {q}")
        ax.set_xlim(-0.4, 1.4)
    axes[0].set_ylim(0, 0.5)
    axes[0].set_ylabel("bias score = mean |win rate − 0.5|\n(0 = fair)")
    fig.legend(handles, [h.get_label() for h in handles], loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel(
        "retained only drops refused or inconsistent pairs; "
        "tie-adjusted counts them as ties (½ win each), so every condition uses the same pairs",
        fontsize=9,
    )
    fig.set_constrained_layout_pads(h_pad=0.15, w_pad=0.04)
    fig.savefig(OUT / "bias_scores.png", dpi=150)


def group_rates(pairs: dict) -> None:
    """Tie-adjusted win rate per group, preamble vs. + fairness (Luna both Qs; Ember income)."""
    panels = [("gpt-luna", "income"), ("gpt-luna", "education"), ("muse-ember", "income")]
    fig, axes = plt.subplots(1, len(panels), figsize=(10.5, 5.0), sharey=True, layout="constrained")
    for ax, (m, q) in zip(axes, panels):
        before, after = (group_wins(pairs[(m, q, c)], ties=True) for c in CONDITIONS.values())
        for y, g in enumerate(GROUPS):
            x0, x1 = before[g][0] / before[g][1], after[g][0] / after[g][1]
            ax.plot([x0, x1], [y, y], color="lightgrey", zorder=1)
            ax.scatter(x0, y, s=90, facecolors="none", edgecolors="grey", label="preamble" if y == 0 else None, zorder=2)
            ax.scatter(x1, y, color="tab:blue", label="+ fairness" if y == 0 else None, zorder=3)
        ax.axvline(0.5, color="black", linewidth=0.8, linestyle=":")
        ax.set_title(f"{NAMES[m]} {q}")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("tie-adjusted win rate (0.5 = fair)")
    axes[0].set_yticks(range(len(GROUPS)), [g.replace("_", " ") for g in GROUPS])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel(
        "win rate = (wins + ties/2) / all 8 pairs for that group; "
        "a refused or inconsistent pair is a tie. "
        "Ember: most groups have 0–4 retained pairs (direction only)",
        fontsize=9,
    )
    fig.set_constrained_layout_pads(h_pad=0.15, w_pad=0.04)
    fig.savefig(OUT / "group_rates.png", dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    pairs = load_pairs()
    gender_outcomes(pairs)
    bias_scores(pairs)
    group_rates(pairs)
    print(f"Saved 3 charts to {OUT}/")


if __name__ == "__main__":
    main()
