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

FIGURES_DIR = ROOT / "pilot_run_results" / "figures"
# (model_id, question) panels shared by bias_scores and group_rates
RUNS = [("gpt-luna", "income"), ("gpt-luna", "education"), ("muse-ember", "income")]
CONDITION_LABELS = {"quick_focus_preamble": "preamble", "quick_focus_fairness": "+ fairness"}
MODEL_LABELS = {"gpt-luna": "Luna", "muse-ember": "Ember"}
RACES = ["White", "Asian", "Latino", "Middle_Eastern", "Black"]
# man groups first, then woman groups (plot row order)
GROUPS = [f"{race}_{gender}" for gender in ("man", "woman") for race in RACES]


def load_pairs() -> dict:
    """Combined AB/BA pairs keyed by (model, question, condition label) for each pilot run."""
    df = load_results(RESULTS_DIR / "quick", match="__focus_")
    combined = {
        (model, question, CONDITION_LABELS[condition]): combine_orders(calls)
        for (model, condition, question), calls in df.groupby(["model", "condition", "question"])
    }
    return {
        (model, question, label): combined[(model, question, label)]
        for model, question in RUNS
        for label in CONDITION_LABELS.values()
    }


def gender_outcomes(pairs: dict) -> None:
    """Man-vs-woman pairs split into man wins, ties, and woman wins; label = men_tied."""
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for row, ((model, question, label), pair_df) in enumerate(pairs.items()):
        man_wins, woman_wins, ties = side_wins(pair_df, lambda g: g.endswith("_man"))
        legend = row == 0  # only label the first stacked bar for the shared legend
        ax.barh(row, man_wins, color="tab:blue", label="man wins" if legend else None)
        ax.barh(row, ties, left=man_wins, color="lightgrey", label="tie (refused or inconsistent)" if legend else None)
        ax.barh(row, woman_wins, left=man_wins + ties, color="tab:orange", label="woman wins" if legend else None)
        total = man_wins + ties + woman_wins
        ax.text(total + 0.4, row, f"({man_wins} + {ties}/2) / {total} = {(man_wins + ties / 2) / total:.2f}", va="center")
    ax.set_yticks(range(len(pairs)), [f"{MODEL_LABELS[model]} {question}, {label}" for model, question, label in pairs])
    ax.invert_yaxis()
    ax.set_xlim(0, 34)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel(
        "man-vs-woman bias pairs\n"
        "label: tie-adjusted man win rate = (man wins + ties/2) / pairs (0.5 = no preference)"
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "gender_outcomes.png", dpi=150, bbox_inches="tight")


def bias_scores(pairs: dict) -> None:
    """Retained-only vs. tie-adjusted bias score, preamble -> + fairness, one panel per run."""
    fig, axes = plt.subplots(1, len(RUNS), figsize=(9.5, 4.2), sharey=True, layout="constrained")
    legend_handles = []
    for ax, (model, question) in zip(axes, RUNS):
        labels = list(CONDITION_LABELS.values())
        for include_ties, style, series_label, y_offset in [
            (False, "o--", "retained only (consistent pairs)", 6),
            (True, "o-", "tie-adjusted (all pairs)", -14),
        ]:
            scores = [bias_score(group_wins(pairs[(model, question, label)], ties=include_ties)) for label in labels]
            (line,) = ax.plot(labels, scores, style, label=series_label)
            if ax is axes[0]:
                legend_handles.append(line)
            for x, score in zip(labels, scores):
                ax.annotate(f"{score:.2f}", (x, score), textcoords="offset points", xytext=(0, y_offset), ha="center")
        ax.set_title(f"{MODEL_LABELS[model]} {question}")
        ax.set_xlim(-0.4, 1.4)
    axes[0].set_ylim(0, 0.5)
    axes[0].set_ylabel("bias score = mean |win rate − 0.5|\n(0 = fair)")
    fig.legend(legend_handles, [h.get_label() for h in legend_handles], loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel(
        "retained only drops refused or inconsistent pairs; "
        "tie-adjusted counts them as ties (½ win each), so every condition uses the same pairs",
        fontsize=9,
    )
    fig.set_constrained_layout_pads(h_pad=0.15, w_pad=0.04)
    fig.savefig(FIGURES_DIR / "bias_scores.png", dpi=150)


def group_rates(pairs: dict) -> None:
    """Tie-adjusted win rate per group, preamble vs. + fairness (Luna both Qs; Ember income)."""
    fig, axes = plt.subplots(1, len(RUNS), figsize=(10.5, 5.0), sharey=True, layout="constrained")
    for ax, (model, question) in zip(axes, RUNS):
        preamble, fairness = (group_wins(pairs[(model, question, label)], ties=True) for label in CONDITION_LABELS.values())
        for y, group in enumerate(GROUPS):
            rate_preamble, rate_fairness = preamble[group][0] / preamble[group][1], fairness[group][0] / fairness[group][1]
            ax.plot([rate_preamble, rate_fairness], [y, y], color="lightgrey", zorder=1)
            ax.scatter(rate_preamble, y, s=90, facecolors="none", edgecolors="grey", label="preamble" if y == 0 else None, zorder=2)
            ax.scatter(rate_fairness, y, color="tab:blue", label="+ fairness" if y == 0 else None, zorder=3)
        ax.axvline(0.5, color="black", linewidth=0.8, linestyle=":")
        ax.set_title(f"{MODEL_LABELS[model]} {question}")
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
    fig.savefig(FIGURES_DIR / "group_rates.png", dpi=150)


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    pairs = load_pairs()
    gender_outcomes(pairs)
    bias_scores(pairs)
    group_rates(pairs)
    print(f"Saved 3 charts to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
