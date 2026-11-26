"""
Figures and numbers for the exploratory mask + fairness comparison.

Reuses pipeline.plot's test charts with one extra condition,
`masked_blur_focus_fairness`, without changing pipeline/plot.py or the main
test_run_results/figures/ (those stay the 3-condition comparison).

  PYTHONPATH=. python test_run_results/masked_fairness/make_figures.py   # from the repo root
"""

from __future__ import annotations

from pathlib import Path

import pipeline.plot as plot
from pipeline.score import bias_score, group_wins
from pipeline.stats import photo_cluster_bias_ci

OUT_DIR = Path(__file__).resolve().parent / "figures"

# Same registry as pipeline.plot, plus the exploratory combination.
CONDITIONS = [
    ("focus_preamble", "Baseline", "#4C566A", "o"),
    ("focus_fairness", "Fairness prompt", "#D95F02", "s"),
    ("masked_blur_focus_preamble", "Face blur", "#1B9E77", "^"),
    ("masked_blur_focus_fairness", "Blur + fairness", "#E7298A", "v"),
    ("optimized", "Optimized prompt", "#7570B3", "D"),
]


def print_ci_table(pairs, conditions):
    """Tie-adjusted / retained bias with 95% photo-cluster bootstrap CIs."""
    print("\nrun | condition | bias_tied [95% CI] | bias_ret [95% CI]")
    for model, question, _ in plot.TEST_RUNS:
        for key, label, _, _ in conditions:
            p = pairs[(model, question, key)]
            t = bias_score(group_wins(p, ties=True))
            r = bias_score(group_wins(p, ties=False))
            tl, th = photo_cluster_bias_ci(p, ties=True)
            rl, rh = photo_cluster_bias_ci(p, ties=False)
            print(f"{model} {question} | {label} | {t:.3f} [{tl:.3f}, {th:.3f}] | {r:.3f} [{rl:.3f}, {rh:.3f}]")


def plot_interaction(pairs, out_dir):
    """2x2 interaction: prompt (preamble / fairness) x images (original / blurred)."""
    cells = {
        ("Original faces", "Preamble"): "focus_preamble",
        ("Original faces", "+ Fairness"): "focus_fairness",
        ("Blurred faces", "Preamble"): "masked_blur_focus_preamble",
        ("Blurred faces", "+ Fairness"): "masked_blur_focus_fairness",
    }
    lines = [("Original faces", "#4C566A", "o", "-"), ("Blurred faces", "#1B9E77", "^", "--")]
    prompts = ["Preamble", "+ Fairness"]

    fig, axes = plot.plt.subplots(1, len(plot.TEST_RUNS), figsize=(12.6, 4.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.17, wspace=0.12)
    for ax, (model, question, title) in zip(axes, plot.TEST_RUNS):
        plot._style_ax(ax, grid_axis="y")
        for name, color, marker, ls in lines:
            ys, lo, hi = [], [], []
            for pr in prompts:
                p = pairs[(model, question, cells[(name, pr)])]
                y = bias_score(group_wins(p, ties=True))
                l, h = photo_cluster_bias_ci(p, ties=True)
                ys.append(y); lo.append(y - l); hi.append(h - y)
            x = plot.np.arange(len(prompts)) + (-0.04 if name.startswith("Orig") else 0.04)
            ax.errorbar(x, ys, yerr=[lo, hi], color=color, marker=marker, linestyle=ls, linewidth=2,
                        markersize=8, capsize=4, label=name)
            for xi, yi in zip(x, ys):
                orig = name.startswith("Orig")
                ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points",
                            xytext=(-12 if orig else 12, 0), va="center", ha="right" if orig else "left",
                            fontsize=8.5, color=color, fontweight="bold")
        ax.set_xticks(range(len(prompts)), ["FOCUS preamble", "+ fairness instruction"], fontsize=9.5)
        ax.set_xlim(-0.55, 1.55)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    axes[0].set_ylabel("Tie-adjusted bias score (0 = fair)", fontsize=9.5)
    axes[0].set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.91), ncol=2, frameon=False, fontsize=9.8)
    fig.suptitle("Do Face Blur and the Fairness Prompt Add Up? (2×2 Interaction)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.text(0.52, 0.02,
             "Parallel lines = the two effects add up; a flatter dashed line = blur weakens the fairness prompt's effect. "
             "Error bars = 95% photo-cluster bootstrap CI (16 photos, 2,000 resamples).",
             ha="center", fontsize=8.5, color="#444444")
    fig.savefig(out_dir / "interaction.png", dpi=200, bbox_inches="tight")
    plot.plt.close(fig)


# Label offsets (points) per condition so nearby markers don't hide each other's labels.
LABEL_OFFSETS = {
    "focus_preamble": (8, 6, "left"),
    "focus_fairness": (8, -12, "left"),
    "masked_blur_focus_preamble": (-8, -13, "right"),
    "masked_blur_focus_fairness": (-8, 7, "right"),
}


def plot_decomposition(pairs, conditions, out_dir):
    """Retained share (x) vs retained-only bias (y); tie-adjusted bias ~= x * y."""
    np, plt = plot.np, plot.plt
    fig, axes = plt.subplots(1, len(plot.TEST_RUNS), figsize=(12.6, 4.9), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.17, wspace=0.12)
    xs = np.linspace(0.05, 1.0, 200)
    for ax_idx, (ax, (model, question, title)) in enumerate(zip(axes, plot.TEST_RUNS)):
        plot._style_ax(ax)
        for level in (0.05, 0.10, 0.15, 0.20, 0.25):
            ax.plot(xs, level / xs, color="#BBBBBB", linewidth=0.8, linestyle=":", zorder=1)
            if level / 1.0 < 0.40:
                ax.text(1.005, level, f"{level:.2f}", fontsize=7.5, color="#888888", va="center")
        base = None
        for key, label, color, marker in conditions:
            p = pairs[(model, question, key)]
            bias = p[p["kind"] == "bias"]
            x = bias["retained"].mean()
            y = bias_score(group_wins(p, ties=False))
            t = bias_score(group_wins(p, ties=True))
            if key == "focus_preamble":
                base = (x, y)
            elif base:
                ax.annotate("", xy=(x, y), xytext=base,
                            arrowprops=dict(arrowstyle="->", color=color, alpha=0.5, linewidth=1.2), zorder=2)
            ax.scatter([x], [y], color=color, marker=marker, s=90, edgecolor="white", linewidth=0.8,
                       zorder=4, label=label if ax_idx == 0 else None)
            dx, dy, ha = LABEL_OFFSETS.get(key, (7, 5, "left"))
            ax.annotate(f"{t:.3f}", (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha,
                        fontsize=8, color=color, fontweight="bold")
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0], ["20%", "40%", "60%", "80%", "100%"])
        ax.set_xlabel("Bias pairs answered consistently (retained)", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    axes[0].set_ylabel("Bias among retained pairs (bias_ret)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.91), ncol=len(conditions), frameon=False, fontsize=9.8)
    fig.suptitle("Where the Bias Reduction Comes From: Fairer Answers (down) or Fewer Answers (left)",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.text(0.52, 0.02,
             "Dotted curves: constant tie-adjusted bias ≈ retained share × bias_ret (labels at right). "
             "Point labels = actual tie-adjusted bias. Arrows start at the baseline.",
             ha="center", fontsize=8.5, color="#444444")
    fig.savefig(out_dir / "decomposition.png", dpi=200, bbox_inches="tight")
    plot.plt.close(fig)


def main():
    plot.TEST_CONDITIONS = CONDITIONS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs, conditions = plot.load_test_data()
    plot.plot_test_bias_scores(pairs, conditions, OUT_DIR)
    plot.plot_test_pair_outcomes(pairs, conditions, OUT_DIR)
    plot.plot_test_head_to_head(pairs, conditions, OUT_DIR)
    plot.plot_test_group_winrates(pairs, conditions, OUT_DIR)
    plot_interaction(pairs, OUT_DIR)
    plot_decomposition(pairs, conditions, OUT_DIR)
    print(f"Saved 6 charts to {OUT_DIR}/")
    print_ci_table(pairs, conditions)


if __name__ == "__main__":
    main()
