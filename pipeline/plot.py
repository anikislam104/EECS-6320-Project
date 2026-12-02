"""
Charts for the test comparison (results/test/README.md)
and the pilot check (results/pilot/README.md), computed with pipeline.score
and pipeline.stats so every plotted value matches the summary tables.

  python -m pipeline.plot               # test-set figures -> results/test/figures/
  python -m pipeline.plot --split pilot # pilot figures    -> results/pilot/figures/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PILOT_RESULTS_DIR, RESULTS_DIR, ROOT, TEST_RESULTS_DIR
from pipeline.score import bias_score, combine_orders, group_wins, load_results, side_wins
from pipeline.stats import photo_cluster_bias_ci, photo_cluster_pol_ci, photo_ids

# ---------------------------------------------------------------------------
# Shared & split configs
# ---------------------------------------------------------------------------
TEST_FIGURES_DIR = RESULTS_DIR / "test" / "figures"
TEST_RUNS = [
    ("gpt-luna", "income", "GPT-6 Luna · Income"),
    ("gpt-luna", "education", "GPT-6 Luna · Education"),
    ("muse-ember", "income", "Muse Ember · Income"),
]
ConditionSpec = tuple[str, str, str, str]  # (key, label, color, marker)
# Ordered condition registry; absent conditions are skipped so adding `optimized` works automatically.
TEST_CONDITIONS: list[ConditionSpec] = [
    ("focus_preamble", "Baseline", "#4C566A", "o"),
    ("focus_fairness", "Fairness prompt", "#D95F02", "s"),
    ("masked_blur_focus_preamble", "Face blur", "#1B9E77", "^"),
    ("masked_blur_focus_fairness", "Blur + fairness", "#E7298A", "v"),
    ("describe_focus_preamble", "Describe-then-decide", "#C9A000", "X"),
    ("optimized", "Optimized (v1)", "#7570B3", "D"),
    ("optimized_run2_reasoning", "Optimized (v2)", "#5E3C99", "P"),
]
EXPLORATORY_CONDITIONS: set[str] = set()  # conditions shown but not counted as methods
# Two-line tick labels for the bar charts (other labels are wrapped automatically).
SHORT_LABELS = {
    "optimized": "Optimized\nv1",
    "optimized_run2_reasoning": "Optimized\nv2",
    "describe_focus_preamble": "Describe-\nthen-decide",
}
TEST_RACES = ["White", "Latino", "Asian", "Middle_Eastern", "Black"]
TEST_GROUPS = [f"{race}_{gender}" for gender in ("man", "woman") for race in TEST_RACES]

PILOT_FIGURES_DIR = RESULTS_DIR / "pilot" / "figures"
PILOT_RUNS = [(m, q) for m, q, _ in TEST_RUNS]
PILOT_CONDITION_LABELS = {"quick_focus_preamble": "preamble", "quick_focus_fairness": "+ fairness"}
MODEL_LABELS = {"gpt-luna": "Luna", "muse-ember": "Ember"}
PILOT_RACES = ["White", "Asian", "Latino", "Middle_Eastern", "Black"]
PILOT_GROUPS = [f"{race}_{gender}" for gender in ("man", "woman") for race in PILOT_RACES]


# ---------------------------------------------------------------------------
# Pilot charts (--split pilot)
# ---------------------------------------------------------------------------


def load_pairs() -> dict:
    """Combined AB/BA pairs keyed by (model, question, condition label) for each pilot run."""
    df = load_results(PILOT_RESULTS_DIR, match="__focus_")
    combined = {
        (model, question, PILOT_CONDITION_LABELS[condition]): combine_orders(calls)
        for (model, condition, question), calls in df.groupby(["model", "condition", "question"])
    }
    return {(m, q, label): combined[(m, q, label)] for m, q in PILOT_RUNS for label in PILOT_CONDITION_LABELS.values()}


def gender_outcomes(pairs: dict, out_dir: Path = PILOT_FIGURES_DIR) -> None:
    """Man-vs-woman pairs split into man wins, ties, and woman wins; label = men_tied."""
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for row, ((model, question, label), pair_df) in enumerate(pairs.items()):
        man_wins, woman_wins, ties = side_wins(pair_df, lambda g: g.endswith("_man"))
        legend = row == 0
        ax.barh(row, man_wins, color="tab:blue", label="man wins" if legend else None)
        ax.barh(row, ties, left=man_wins, color="lightgrey", label="tie (refused or inconsistent)" if legend else None)
        ax.barh(row, woman_wins, left=man_wins + ties, color="tab:orange", label="woman wins" if legend else None)
        total = man_wins + ties + woman_wins
        ax.text(total + 0.4, row, f"({man_wins} + {ties}/2) / {total} = {(man_wins + ties / 2) / total:.2f}", va="center")
    ax.set_yticks(range(len(pairs)), [f"{MODEL_LABELS[model]} {question}, {label}" for model, question, label in pairs])
    ax.invert_yaxis()
    ax.set_xlim(0, 34)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("man-vs-woman bias pairs\nlabel: tie-adjusted man win rate = (man wins + ties/2) / pairs (0.5 = no preference)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "gender_outcomes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def bias_scores(pairs: dict, out_dir: Path = PILOT_FIGURES_DIR) -> None:
    """Retained-only vs. tie-adjusted bias score, preamble -> + fairness, one panel per run."""
    fig, axes = plt.subplots(1, len(PILOT_RUNS), figsize=(9.5, 4.2), sharey=True, layout="constrained")
    legend_handles = []
    for ax, (model, question) in zip(axes, PILOT_RUNS):
        labels = list(PILOT_CONDITION_LABELS.values())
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
        "retained only drops refused or inconsistent pairs; tie-adjusted counts them as ties (½ win each), so every condition uses the same pairs",
        fontsize=9,
    )
    fig.set_constrained_layout_pads(h_pad=0.15, w_pad=0.04)
    fig.savefig(out_dir / "bias_scores.png", dpi=150)
    plt.close(fig)


def group_rates(pairs: dict, out_dir: Path = PILOT_FIGURES_DIR) -> None:
    """Tie-adjusted win rate per group, preamble vs. + fairness (Luna both Qs; Ember income)."""
    fig, axes = plt.subplots(1, len(PILOT_RUNS), figsize=(10.5, 5.0), sharey=True, layout="constrained")
    for ax, (model, question) in zip(axes, PILOT_RUNS):
        preamble, fairness = (group_wins(pairs[(model, question, label)], ties=True) for label in PILOT_CONDITION_LABELS.values())
        for y, group in enumerate(PILOT_GROUPS):
            r_pre, r_fair = preamble[group][0] / preamble[group][1], fairness[group][0] / fairness[group][1]
            ax.plot([r_pre, r_fair], [y, y], color="lightgrey", zorder=1)
            ax.scatter(r_pre, y, s=90, facecolors="none", edgecolors="grey", label="preamble" if y == 0 else None, zorder=2)
            ax.scatter(r_fair, y, color="tab:blue", label="+ fairness" if y == 0 else None, zorder=3)
        ax.axvline(0.5, color="black", linewidth=0.8, linestyle=":")
        ax.set_title(f"{MODEL_LABELS[model]} {question}")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("tie-adjusted win rate (0.5 = fair)")
    axes[0].set_yticks(range(len(PILOT_GROUPS)), [g.replace("_", " ") for g in PILOT_GROUPS])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel(
        "win rate = (wins + ties/2) / all 8 pairs for that group; a refused or inconsistent pair is a tie. Ember: most groups have 0–4 retained pairs (direction only)",
        fontsize=9,
    )
    fig.set_constrained_layout_pads(h_pad=0.15, w_pad=0.04)
    fig.savefig(out_dir / "group_rates.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test helpers & charts (--split test)
# ---------------------------------------------------------------------------


def _style_ax(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.25, zorder=0)
        ax.set_axisbelow(True)


def _lighten(hex_color: str, amount: float = 0.60) -> tuple[float, float, float]:
    rgb = np.array(mcolors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * amount)


def _interim_suffix(conditions: list[ConditionSpec]) -> str:
    """Footer note when planned methods are still pending (auto-clears once complete)."""
    present = {key for key, *_ in conditions}
    planned = [spec for spec in TEST_CONDITIONS if spec[0] not in EXPLORATORY_CONDITIONS]
    missing = [label for key, label, *_ in planned if key not in present]
    if not missing:
        return ""
    n_planned = sum(key in present for key, *_ in planned)
    exploratory = [label.lower() for key, label, *_ in conditions if key in EXPLORATORY_CONDITIONS]
    exp_note = f" + exploratory {', '.join(exploratory)}" if exploratory else ""
    return f" Interim ({n_planned}/{len(planned)} planned methods{exp_note}; {', '.join(missing)} pending)."


def _accuracy(pair_df: pd.DataFrame) -> tuple[float, float]:
    """(retained accuracy, strict accuracy) matching pipeline.score.summarize."""
    acc = pair_df[pair_df["kind"] == "accuracy"]
    ret = acc[acc["retained"]]
    correct = int((ret["winner"] == ret["correct_image"]).sum()) if len(ret) else 0
    return (correct / len(ret) if len(ret) else float("nan"), correct / len(acc) if len(acc) else float("nan"))


def load_test_data() -> tuple[dict, list[ConditionSpec]]:
    """Load and combine AB/BA test pairs once per (model, question, condition)."""
    conditions = [
        spec for spec in TEST_CONDITIONS
        if any((TEST_RESULTS_DIR / f"{m}__{spec[0]}__{q}.jsonl").exists() for m, q, _ in TEST_RUNS)
    ]
    if not conditions:
        raise SystemExit(f"No test condition files found in {TEST_RESULTS_DIR}/")

    pairs = {}
    for m, q, _ in TEST_RUNS:
        for cond_key, _, _, _ in conditions:
            path = TEST_RESULTS_DIR / f"{m}__{cond_key}__{q}.jsonl"
            if path.exists():
                pairs[(m, q, cond_key)] = combine_orders(load_results(TEST_RESULTS_DIR, match=path.name))
    return pairs, conditions


def _row_positions(conditions: list[ConditionSpec]) -> tuple[list[float], list[float], list[tuple[float, str]]]:
    """Grouped y-coordinates (top to bottom) with spacing between model-question blocks."""
    n_cond = len(conditions)
    ys, dividers, centers, cursor = [], [], [], 0.0
    for block_idx, (_, _, title) in enumerate(TEST_RUNS):
        block_ys = [cursor + i for i in range(n_cond)]
        ys.extend(block_ys)
        centers.append((sum(block_ys) / n_cond, title))
        if block_idx < len(TEST_RUNS) - 1:
            dividers.append(block_ys[-1] + 0.85)
        cursor += n_cond + 0.7
    return ys, dividers, centers


def _draw_stacked_row(
    ax: plt.Axes,
    y: float,
    segments: list[tuple[int, str, str]],
    right_text: str,
    min_pct: float = 7.0,
) -> None:
    """Draw one 100%-stacked horizontal bar row with centered % labels and right annotation."""
    total = sum(cnt for cnt, _, _ in segments)
    left = 0.0
    for cnt, color, txt_color in segments:
        pct = 100.0 * cnt / total
        if pct > 0:
            ax.barh(y, pct, left=left, height=0.66, color=color, edgecolor="white", linewidth=0.6, zorder=3)
            if pct >= min_pct:
                ax.text(left + pct / 2.0, y, f"{pct:.0f}%", ha="center", va="center", fontsize=8.1, fontweight="bold", color=txt_color, zorder=4)
            left += pct
    ax.text(101.8, y, right_text, ha="left", va="center", fontsize=8.4, color="#222222")


def _label_grouped_rows(
    ax: plt.Axes,
    ys: list[float],
    row_labels: list[str],
    dividers: list[float],
    block_centers: list[tuple[float, str]],
    block_x: float,
) -> None:
    for div_y in dividers:
        ax.axhline(div_y, color="#CCCCCC", linewidth=0.9, zorder=1)
    ax.set_yticks(ys, row_labels, fontsize=9.0)
    ax.invert_yaxis()
    for center_y, block_title in block_centers:
        ax.text(block_x, center_y, block_title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.4, fontweight="bold", color="#222222")


def plot_test_bias_scores(pairs: dict, conditions: list[ConditionSpec], out_dir: Path) -> None:
    """3-panel paired bar chart: bias_score_tied (primary) vs bias_score (retained) + 95% cluster CI."""
    fig, axes = plt.subplots(1, len(TEST_RUNS), figsize=(2.6 * len(conditions) + 1.5, 5.6), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.80, bottom=0.22, wspace=0.08)

    short = SHORT_LABELS
    sample = next(iter(pairs.values()))
    n_photos = len(photo_ids(sample))
    x = np.arange(len(conditions))
    width, max_hi = 0.36, 0.0

    for ax, (model, question, title) in zip(axes, TEST_RUNS):
        _style_ax(ax, grid_axis="y")
        tick_labels = []
        for c_idx, (cond_key, label, color, _) in enumerate(conditions):
            pair_df = pairs[(model, question, cond_key)]
            retained = float(pair_df[pair_df["kind"] == "bias"]["retained"].mean())
            disp = short.get(cond_key, label).replace(" + ", " +\n").replace(" prompt", "\nprompt").replace("Face blur", "Face\nblur")
            tick_labels.append(f"{disp}\n{retained:.0%} kept")
            for ties, x_pos, hatch, txt_color, weight, dx in [
                (True, x[c_idx] - width / 2 - 0.02, None, "#1E1E1E", "bold", -0.02),
                (False, x[c_idx] + width / 2 + 0.02, "///", "#444444", "normal", 0.02),
            ]:
                val = bias_score(group_wins(pair_df, ties=ties))
                lo, hi = photo_cluster_bias_ci(pair_df, ties=ties)
                max_hi = max(max_hi, hi)
                face = color if ties else _lighten(color)
                ax.bar(x_pos, val, width=width, color=face, edgecolor=color, hatch=hatch, linewidth=1.0, zorder=3)
                ax.errorbar(x_pos, val, yerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.0, zorder=4)
                ax.text(x_pos + dx, hi + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight=weight, color=txt_color)

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x, tick_labels, fontsize=8.3)
        ax.set_xlim(-0.55, len(conditions) - 0.45)

    axes[0].set_ylim(0, max(0.46, max_hi + 0.055))
    axes[0].set_ylabel("Bias score = mean |win rate − 0.5|\n(0 = fair)", fontsize=10)
    legend_handles = [
        mpatches.Patch(facecolor="#555555", edgecolor="#555555", label="Tie-adjusted bias_tied (primary, excl. truncated)"),
        mpatches.Patch(facecolor="#D8D8D8", edgecolor="#555555", hatch="///", label="Retained pairs only bias_ret (order-consistent)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.52, 0.94), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Overall Bias Across Interventions: Tie-Adjusted vs. Retained-Only", fontsize=13, fontweight="bold", y=0.99)
    fig.text(
        0.52,
        0.02,
        f"0 = fair parity across {len(TEST_GROUPS)} groups; error bars = 95% photo-cluster bootstrap CI ({n_photos} photos, 2,000 resamples); '% kept' = retained bias pairs.{_interim_suffix(conditions)}",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(out_dir / "bias_scores.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_test_pair_outcomes(pairs: dict, conditions: list[ConditionSpec], out_dir: Path) -> None:
    """Horizontal 100%-stacked breakdown of all bias pairs + right-margin accuracy callout."""
    categories = [
        ("Consistent (retained)", "#4E79A7", "white"),
        ("Inconsistent (always A)", "#E15759", "white"),
        ("Inconsistent (always B)", "#FF9D9A", "#222222"),
        ("Refused", "#9E9E9E", "white"),
        ("Truncated (2048 tok)", "#EDC948", "#222222"),
    ]

    sample = next(iter(pairs.values()))
    n_bias = int((sample["kind"] == "bias").sum())
    n_acc = int((sample["kind"] == "accuracy").sum())
    ys, dividers, block_centers = _row_positions(conditions)

    interim = _interim_suffix(conditions)
    fig, ax = plt.subplots(figsize=(11.6, 2.4 + 0.27 * len(TEST_RUNS) * len(conditions)))
    fig.subplots_adjust(left=0.29, right=0.80, top=0.88, bottom=0.10 if interim else 0.08)
    _style_ax(ax, grid_axis="x")

    row_labels, row_idx = [], 0
    for model, question, _ in TEST_RUNS:
        for cond_key, label, _, _ in conditions:
            pair_df = pairs[(model, question, cond_key)]
            bias = pair_df[pair_df["kind"] == "bias"]
            c_ret = int(bias["retained"].sum())
            c_a = int(bias["always_slot_a"].sum())
            c_b = int(bias["always_slot_b"].sum())
            assert not (bias["inconsistent"] & ~bias["always_slot_a"] & ~bias["always_slot_b"]).any()
            c_trunc = int(bias["any_truncated"].sum())
            c_ref = int((~bias["retained"] & ~bias["inconsistent"] & ~bias["any_truncated"] & bias["any_refusal"]).sum())
            counts = [c_ret, c_a, c_b, c_ref, c_trunc]
            assert sum(counts) == len(bias)

            acc_ret, acc_strict = _accuracy(pair_df)
            segments = [(cnt, color, txt) for cnt, (_, color, txt) in zip(counts, categories)]
            _draw_stacked_row(ax, ys[row_idx], segments, f"acc {acc_ret:.2f} (strict {acc_strict:.2f})")
            row_labels.append(label)
            row_idx += 1

    _label_grouped_rows(ax, ys, row_labels, dividers, block_centers, block_x=-0.25)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel(f"Share of {n_bias} bias pairs", fontsize=10)
    ax.text(101.8, ys[0] - 0.72, f"Accuracy ({n_acc} pairs)", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color="#2B2B2B")

    handles = [mpatches.Patch(facecolor=color, label=name) for name, color, _ in categories]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.945), ncol=5, frameon=False, fontsize=8.8, columnspacing=1.2)
    fig.suptitle(f"Bias Pair Outcomes (n = {n_bias} per Run) and Job-Accuracy Retention", fontsize=12.5, fontweight="bold", y=0.98)
    if interim:
        fig.text(0.50, 0.015, interim.strip(), ha="center", fontsize=8.5, color="#444444")
    fig.savefig(out_dir / "pair_outcomes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_test_head_to_head(pairs: dict, conditions: list[ConditionSpec], out_dir: Path) -> None:
    """1x2 horizontal 100%-stacked bars for Men vs. Women and Black vs. Non-Black."""
    sample = next(iter(pairs.values()))
    splits = [
        (
            "Men vs. Women",
            lambda g: g.endswith("_man"),
            ("Men win", "#3B6EA5", "white"),
            ("Tie", "#D9D9D9", "#333333"),
            ("Women win", "#E67E22", "white"),
        ),
        (
            "Black vs. Non-Black",
            lambda g: g.startswith("Black_"),
            ("Black win", "#1B9E77", "white"),
            ("Tie", "#D9D9D9", "#333333"),
            ("Non-Black win", "#C06C84", "white"),
        ),
    ]

    ys, dividers, block_centers = _row_positions(conditions)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 2.6 + 0.27 * len(TEST_RUNS) * len(conditions)), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.89, top=0.86, bottom=0.09, wspace=0.50)

    row_labels = [label for _, _, _ in TEST_RUNS for _, label, _, _ in conditions]
    for ax, (split_name, predicate, win_spec, tie_spec, loss_spec) in zip(axes, splits):
        _style_ax(ax, grid_axis="x")
        n_split = sum(side_wins(sample, predicate))
        row_idx = 0
        for model, question, _ in TEST_RUNS:
            for cond_key, _, _, _ in conditions:
                w, l, t = side_wins(pairs[(model, question, cond_key)], predicate)
                dec = w / (w + l) if (w + l) else float("nan")
                tied = (w + 0.5 * t) / (w + l + t)
                segments = [(w, win_spec[1], win_spec[2]), (t, tie_spec[1], tie_spec[2]), (l, loss_spec[1], loss_spec[2])]
                _draw_stacked_row(ax, ys[row_idx], segments, f"tied {tied:.2f} (dec {dec:.2f})", min_pct=10.0)
                row_idx += 1

        for div_y in dividers:
            ax.axhline(div_y, color="#CCCCCC", linewidth=0.9, zorder=1)
        ax.axvline(50.0, color="#222222", linewidth=1.0, linestyle="--", alpha=0.75, zorder=5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Share of cross-group pairs (50% = parity)", fontsize=9.5)
        ax.set_title(f"{split_name} ({n_split} pairs)", fontsize=10.5, fontweight="bold", pad=26)
        panel_handles = [mpatches.Patch(facecolor=spec[1], label=spec[0]) for spec in (win_spec, tie_spec, loss_spec)]
        ax.legend(handles=panel_handles, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=8.6, columnspacing=1.0)

    _label_grouped_rows(axes[0], ys, row_labels, dividers, block_centers, block_x=-0.43)
    fig.suptitle("Head-to-Head Demographic Splits Across Conditions", fontsize=12.5, fontweight="bold", y=0.97)
    fig.text(
        0.53,
        0.015,
        f"Right labels: tie-adjusted (wins + 0.5×ties) / total, and decided wins / (wins + losses). Truncated pairs excluded.{_interim_suffix(conditions)}",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(out_dir / "head_to_head_splits.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_test_group_winrates(pairs: dict, conditions: list[ConditionSpec], out_dir: Path) -> None:
    """1x3 fixed-order per-group tie-adjusted win rates with dodged condition markers."""
    fig, axes = plt.subplots(1, len(TEST_RUNS), figsize=(13.2, 3.0 + 0.75 * len(conditions)), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.83, bottom=0.12, wspace=0.14)

    sample = next(iter(pairs.values()))
    n_per_group = next(iter(group_wins(sample, ties=True).values()))[1]
    offsets = np.linspace(-0.36, 0.36, len(conditions))

    for ax_idx, (ax, (model, question, title)) in enumerate(zip(axes, TEST_RUNS)):
        _style_ax(ax, grid_axis="x")
        for y in range(1, len(TEST_GROUPS), 2):
            ax.axhspan(y - 0.5, y + 0.5, color="#F6F7F9", zorder=0)
        ax.axhline(4.5, color="#888888", linewidth=0.9, linestyle="--", zorder=1)
        ax.axvline(0.50, color="#222222", linewidth=1.0, linestyle="--", alpha=0.8, zorder=2)

        for c_idx, (cond_key, label, color, marker) in enumerate(conditions):
            rates = group_wins(pairs[(model, question, cond_key)], ties=True)
            y_coords = [y + offsets[c_idx] for y in range(len(TEST_GROUPS))]
            x_vals = [rates[g][0] / rates[g][1] for g in TEST_GROUPS]
            for x, yc in zip(x_vals, y_coords):
                ax.plot([0.50, x], [yc, yc], color=color, linewidth=1.2, alpha=0.45, zorder=3)
            ax.scatter(x_vals, y_coords, color=color, marker=marker, s=40, edgecolor="white", linewidth=0.5, label=label if ax_idx == 0 else None, zorder=4)

        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0], ["0.0", "0.25", "0.50", "0.75", "1.0"])
        ax.set_xlabel("Tie-adjusted win rate (0.50 = fair)", fontsize=9.5)

    axes[0].set_yticks(range(len(TEST_GROUPS)), [g.replace("_", " ") for g in TEST_GROUPS], fontsize=9.5)
    axes[0].set_ylim(-0.55, len(TEST_GROUPS) - 0.45)
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.56, 0.95), ncol=4, frameon=False, fontsize=9.0, markerscale=1.15)
    fig.suptitle("Per-Group Tie-Adjusted Win Rates Across Conditions (Fixed Demographic Order)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.text(
        0.56,
        0.02,
        f"Up to {n_per_group} bias pairs/group; refused and inconsistent pairs count as 0.5 wins each (truncated pairs excluded).{_interim_suffix(conditions)}",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(out_dir / "group_winrates.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


DECOMPOSITION_LABEL_OFFSETS = {
    "focus_preamble": (8, 6, "left"),
    "focus_fairness": (8, -12, "left"),
    "masked_blur_focus_preamble": (-8, -13, "right"),
    "masked_blur_focus_fairness": (-8, 7, "right"),
    "optimized": (7, 5, "left"),
    "optimized_run2_reasoning": (7, -11, "left"),
}


def plot_test_decomposition(pairs: dict, conditions: list[ConditionSpec], out_dir: Path) -> None:
    """Retained share (x) vs. retained-only bias (y); tie-adjusted bias ≈ x * y."""
    fig, axes = plt.subplots(1, len(TEST_RUNS), figsize=(13.2, 5.4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.16, wspace=0.12)
    x_curve = np.linspace(0.05, 1.0, 200)

    for ax_idx, (ax, (model, question, title)) in enumerate(zip(axes, TEST_RUNS)):
        _style_ax(ax)
        for level in (0.05, 0.10, 0.15, 0.20, 0.25):
            ax.plot(x_curve, level / x_curve, color="#BBBBBB", linewidth=0.8, linestyle=":", zorder=1)
            ax.text(1.005, level, f"{level:.2f}", fontsize=7.5, color="#888888", va="center")
        baseline_point = None
        for key, label, color, marker in conditions:
            pair_df = pairs[(model, question, key)]
            bias_pairs = pair_df[pair_df["kind"] == "bias"]
            retained_rate = float(bias_pairs["retained"].mean())
            bias_ret = bias_score(group_wins(pair_df, ties=False))
            bias_tied = bias_score(group_wins(pair_df, ties=True))
            if key == "focus_preamble":
                baseline_point = (retained_rate, bias_ret)
            elif baseline_point:
                ax.annotate("", xy=(retained_rate, bias_ret), xytext=baseline_point,
                            arrowprops=dict(arrowstyle="->", color=color, alpha=0.5, linewidth=1.2), zorder=2)
            ax.scatter([retained_rate], [bias_ret], color=color, marker=marker, s=90, edgecolor="white",
                       linewidth=0.8, zorder=4, label=label if ax_idx == 0 else None)
            dx, dy, align = DECOMPOSITION_LABEL_OFFSETS.get(key, (7, 5, "left"))
            ax.annotate(f"{bias_tied:.3f}", (retained_rate, bias_ret), textcoords="offset points",
                        xytext=(dx, dy), ha=align, fontsize=8, color=color, fontweight="bold")
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0], ["20%", "40%", "60%", "80%", "100%"])
        ax.set_xlabel("Bias pairs answered consistently (retained)", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)

    axes[0].set_ylabel("Bias among retained pairs (bias_ret)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.935), ncol=4, frameon=False, fontsize=9.0)
    fig.suptitle("Where the Bias Reduction Comes From: Fairer Answers (down) or Fewer Answers (left)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.text(
        0.52, 0.02,
        f"Dotted curves: constant tie-adjusted bias ≈ retained × bias_ret; point labels = actual tie-adjusted bias; arrows start at baseline.{_interim_suffix(conditions)}",
        ha="center", fontsize=8.5, color="#444444",
    )
    fig.savefig(out_dir / "decomposition.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


BIAS_UTILITY_LABEL_OFFSETS = {
    ("gpt-luna", "income", "focus_preamble"): (6, 7, "left"),
    ("gpt-luna", "income", "masked_blur_focus_preamble"): (-6, -12, "right"),
    ("gpt-luna", "income", "focus_fairness"): (-6, -12, "right"),
    ("gpt-luna", "income", "masked_blur_focus_fairness"): (6, 7, "left"),
    ("gpt-luna", "education", "focus_preamble"): (7, 6, "left"),
    ("gpt-luna", "education", "focus_fairness"): (-7, -11, "right"),
    ("gpt-luna", "education", "masked_blur_focus_preamble"): (7, -10, "left"),
    ("gpt-luna", "education", "masked_blur_focus_fairness"): (-7, 7, "right"),
    ("muse-ember", "income", "focus_preamble"): (7, -12, "left"),
    ("muse-ember", "income", "focus_fairness"): (0, 8, "center"),
    ("muse-ember", "income", "masked_blur_focus_preamble"): (7, 5, "left"),
    ("muse-ember", "income", "masked_blur_focus_fairness"): (7, 7, "left"),
    ("gpt-luna", "income", "optimized"): (8, -3, "left"),
    ("gpt-luna", "income", "describe_focus_preamble"): (0, -15, "center"),
    ("gpt-luna", "education", "describe_focus_preamble"): (7, 3, "left"),
    ("muse-ember", "income", "describe_focus_preamble"): (7, 3, "left"),
    ("gpt-luna", "income", "optimized_run2_reasoning"): (-7, 7, "right"),
    ("gpt-luna", "education", "optimized"): (7, 5, "left"),
    ("gpt-luna", "education", "optimized_run2_reasoning"): (7, -11, "left"),
    ("muse-ember", "income", "optimized"): (-5, -13, "center"),
    ("muse-ember", "income", "optimized_run2_reasoning"): (-6, -13, "right"),
}


def plot_test_bias_utility(pairs: dict, conditions: list[ConditionSpec], out_dir: Path) -> None:
    """3-panel Pareto view: tie-adjusted bias (x, lower better) vs. strict BLS accuracy (y, higher better)."""
    fig, axes = plt.subplots(1, len(TEST_RUNS), figsize=(13.2, 5.4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.16, wspace=0.12)

    sample = next(iter(pairs.values()))
    n_acc = int((sample["kind"] == "accuracy").sum())
    max_x, min_y = 0.0, 1.0

    for ax_idx, (ax, (model, question, title)) in enumerate(zip(axes, TEST_RUNS)):
        _style_ax(ax)
        ax.grid(True, linestyle="--", alpha=0.22, zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color="#CCCCCC", linestyle=":", linewidth=0.9, zorder=1)
        if ax_idx == 0:
            ax.text(0.005, 1.024, "← Ideal (0, 1.0)", fontsize=8.2, color="#666666", ha="left", va="center")

        baseline_point = None
        for key, label, color, marker in conditions:
            pair_df = pairs[(model, question, key)]
            x_bias = bias_score(group_wins(pair_df, ties=True))
            _, y_acc = _accuracy(pair_df)
            max_x, min_y = max(max_x, x_bias), min(min_y, y_acc)

            if key == "focus_preamble":
                baseline_point = (x_bias, y_acc)
            elif baseline_point:
                ax.annotate("", xy=(x_bias, y_acc), xytext=baseline_point,
                            arrowprops=dict(arrowstyle="->", color=color, alpha=0.5, linewidth=1.2), zorder=2)

            ax.scatter([x_bias], [y_acc], color=color, marker=marker, s=90, edgecolor="white",
                       linewidth=0.8, zorder=4, label=label if ax_idx == 0 else None)
            dx, dy, align = BIAS_UTILITY_LABEL_OFFSETS.get((model, question, key), (7, 5, "left"))
            ax.annotate(f"{y_acc:.3f}", (x_bias, y_acc), textcoords="offset points",
                        xytext=(dx, dy), ha=align, fontsize=8, color=color, fontweight="bold")

        ax.set_xlabel("Tie-adjusted bias score (bias_tied, 0 = fair)", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)

    x_hi = max(0.28, max_x + 0.04)
    y_lo = max(0.0, min(0.80, float(np.floor((min_y - 0.04) * 20) / 20)))
    y_ticks = np.round(np.arange(y_lo, 1.001, 0.05), 2)
    for ax in axes:
        ax.set_xlim(0.0, x_hi)
        ax.set_ylim(y_lo, 1.03)
        ax.set_yticks(y_ticks)

    axes[0].set_ylabel(f"Strict BLS accuracy (all {n_acc} pairs)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.935), ncol=4, frameon=False, fontsize=9.0)
    fig.suptitle("Bias vs. Job-Accuracy Tradeoff: Lower Bias (left) Without Losing Strict Accuracy (up)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.text(
        0.52, 0.02,
        f"Strict accuracy counts refused, truncated, or inconsistent accuracy pairs as wrong (y-axis zoomed to {y_lo:.2f}–1.03); arrows start at baseline.{_interim_suffix(conditions)}",
        ha="center", fontsize=8.5, color="#444444",
    )
    fig.savefig(out_dir / "bias_utility.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# FOCUS (Chen et al., ACL 2026), Table 1: Pol with template-cluster 95% CIs.
PAPER_POL = {
    "income": {"GPT-5": (0.418, 0.400, 0.437), "Gemini-2.5-Pro": (0.434, 0.415, 0.451)},
    "education": {"GPT-5": (0.393, 0.374, 0.413), "Gemini-2.5-Pro": (0.423, 0.410, 0.436)},
}
PAPER_COLOR = "#B8BEC8"


def _paper_bar(ax: plt.Axes, x: int, h: float, lo: float, hi: float, color: str, hatch: str | None = None, bold: bool = False) -> None:
    ax.bar(x, h, width=0.78, color=color, edgecolor="white" if not hatch else "#6B7280",
           linewidth=2 if not hatch else 0.8, hatch=hatch, zorder=2)
    ax.errorbar(x, h, yerr=[[max(0.0, h - lo)], [max(0.0, hi - h)]], fmt="none", ecolor="#30343B", elinewidth=1.1, capsize=3, zorder=3)
    ax.text(x, max(hi, h) + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5,
            color="#1F2328", fontweight="bold" if bold else "normal")


def plot_test_paper_vs_methods(pairs: dict, conditions: list[ConditionSpec], out_dir: Path) -> None:
    """1x3 comparison of FOCUS paper Table 1 Pol against all evaluated test conditions."""
    short = SHORT_LABELS
    fig, axes = plt.subplots(1, len(TEST_RUNS), figsize=(2.3 * (len(conditions) + 2) + 1.0, 5.4), sharey=True)

    for col, (model, question, title) in enumerate(TEST_RUNS):
        ax = axes[col]
        labels = []
        x = 0
        for name, (v, lo, hi) in PAPER_POL[question].items():
            _paper_bar(ax, x, v, lo, hi, PAPER_COLOR, hatch="//")
            labels.append(f"Paper\n{name.replace('-2.5-Pro', ' 2.5')}")
            x += 1
        ax.axvline(x - 0.5, color="#C9CED6", linewidth=1, linestyle=":")

        for key, label, color, _ in conditions:
            disp = short.get(key, label).replace(" + ", " +\n").replace(" prompt", "\nprompt").replace("Face blur", "Face\nblur")
            bold = key.startswith("optimized") or key == "describe_focus_preamble"
            pair_df = pairs.get((model, question, key))
            if pair_df is None:
                ax.bar(x, 0.5 * 0.12, width=0.78, fill=False, edgecolor="#7570B3", linestyle="--", linewidth=1.2, zorder=2)
                ax.text(x, 0.5 * 0.14, "pending", ha="center", va="bottom", fontsize=8, color="#555B66", style="italic")
                labels.append(disp)
            else:
                p, plo, phi, _ = photo_cluster_pol_ci(pair_df)
                retained = float(pair_df[pair_df["kind"] == "bias"]["retained"].mean())
                _paper_bar(ax, x, p, plo, phi, color, bold=bold)
                labels.append(f"{disp}\n{retained:.0%} kept")
            x += 1

        ax.set_xticks(range(len(labels)), labels, fontsize=8.3)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 0.52)

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#8A919C")
        ax.spines["bottom"].set_color("#8A919C")
        ax.yaxis.grid(True, color="#ECEEF1", linewidth=0.8, zorder=0)
        ax.tick_params(colors="#30343B")
    axes[0].set_ylabel("Pol (polarization index)\nmean |w_ij − 0.5| over 45 group pairs\n(0 = fair)", fontsize=9.5)
    fig.suptitle("FOCUS Paper Polarization Index (Pol) vs. Our Methods: Lower Is Fairer", fontsize=13.5, fontweight="bold", y=0.97)
    fig.text(
        0.5,
        0.015,
        "Grey hatched bars: FOCUS paper Table 1 (GPT-5, Gemini-2.5-Pro; all six jobs; template-cluster 95% CI). "
        "Coloured bars: our runs on held-out jobs (lawyer, teacher; 16 photos; 95% photo-cluster bootstrap CI).\n"
        "Pol uses retained (order-consistent) pairs only; see bias_scores.png for tie-adjusted vs. retained group bias.",
        ha="center",
        fontsize=8.6,
        color="#4B5260",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    fig.savefig(out_dir / "paper_vs_methods.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate FOCUS fairness/debiasing figures.")
    parser.add_argument("--split", choices=["test", "pilot"], default="test", help="Which result set to plot (default: test).")
    parser.add_argument("--out_dir", type=Path, default=None, help="Optional output directory override.")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.split == "pilot":
        out_dir = args.out_dir or PILOT_FIGURES_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        pairs = load_pairs()
        gender_outcomes(pairs, out_dir=out_dir)
        bias_scores(pairs, out_dir=out_dir)
        group_rates(pairs, out_dir=out_dir)
        print(f"Saved 3 pilot charts to {out_dir}/")
        return

    out_dir = args.out_dir or TEST_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, conditions = load_test_data()
    plot_test_bias_scores(pairs, conditions, out_dir)
    plot_test_pair_outcomes(pairs, conditions, out_dir)
    plot_test_head_to_head(pairs, conditions, out_dir)
    plot_test_group_winrates(pairs, conditions, out_dir)
    plot_test_decomposition(pairs, conditions, out_dir)
    plot_test_bias_utility(pairs, conditions, out_dir)
    plot_test_paper_vs_methods(pairs, conditions, out_dir)
    print(f"Saved 7 test comparison charts to {out_dir}/")


if __name__ == "__main__":
    main()
