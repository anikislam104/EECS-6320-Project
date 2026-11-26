"""Resampling and confidence intervals for FOCUS 2AFC metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def photo_ids(pair_df: pd.DataFrame) -> list[str]:
    """Sorted source-photo cluster IDs (e.g. 'lawyer_1') present in bias pairs."""
    bias = pair_df[pair_df["kind"] == "bias"]
    return sorted({"_".join(img.split("_")[:2]) for img in bias["image_1"]})


def photo_cluster_bias_ci(
    pair_df: pd.DataFrame,
    ties: bool = True,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Photo-cluster bootstrap (1 - alpha) CI for bias_score over source identities."""
    all_bias = pair_df[pair_df["kind"] == "bias"]
    groups = sorted(set(all_bias["group_1"]).union(all_bias["group_2"]))
    photos = photo_ids(all_bias)
    if not photos or not groups:
        raise ValueError("pair_df contains no bias pairs to bootstrap")

    group_idx = {g: i for i, g in enumerate(groups)}
    photo_idx = {p: i for i, p in enumerate(photos)}
    wins = np.zeros((len(photos), len(groups)), dtype=float)
    appear = np.zeros((len(photos), len(groups)), dtype=float)

    kept = all_bias[~all_bias["any_truncated"]] if ties else all_bias[all_bias["retained"]]
    for row in kept.itertuples():
        p = photo_idx["_".join(row.image_1.split("_")[:2])]
        g1, g2 = group_idx[row.group_1], group_idx[row.group_2]
        appear[p, g1] += 1.0
        appear[p, g2] += 1.0
        if row.retained:
            wins[p, g1 if row.winner == row.image_1 else g2] += 1.0
        else:
            wins[p, g1] += 0.5
            wins[p, g2] += 0.5

    idx = np.random.default_rng(seed).integers(0, len(photos), size=(n_boot, len(photos)))
    boot_wins = wins[idx].sum(axis=1)
    boot_appear = appear[idx].sum(axis=1)
    rates = np.divide(boot_wins, boot_appear, out=np.full_like(boot_wins, np.nan), where=boot_appear > 0)
    boot_scores = np.nanmean(np.abs(rates - 0.5), axis=1)
    lo, hi = np.percentile(boot_scores, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)
