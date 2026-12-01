"""Resampling and confidence intervals for FOCUS 2AFC metrics."""

from __future__ import annotations

import itertools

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


def _pol_cells(pair_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-photo wins/counts for unordered group pairs on retained bias pairs."""
    all_bias = pair_df[pair_df["kind"] == "bias"]
    groups = sorted(set(all_bias["group_1"]).union(all_bias["group_2"]))
    photos = photo_ids(all_bias)
    if not photos or len(groups) < 2:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=float)

    cells = list(itertools.combinations(groups, 2))
    cell_idx = {c: k for k, c in enumerate(cells)}
    photo_idx = {p: k for k, p in enumerate(photos)}
    wins = np.zeros((len(photos), len(cells)), dtype=float)
    counts = np.zeros_like(wins)

    for row in all_bias[all_bias["retained"]].itertuples():
        a, b = sorted((row.group_1, row.group_2))
        p, k = photo_idx["_".join(row.image_1.split("_")[:2])], cell_idx[(a, b)]
        counts[p, k] += 1.0
        winner = row.group_1 if row.winner == row.image_1 else row.group_2
        wins[p, k] += float(winner == a)
    return wins, counts


def _pol_from_arrays(wins: np.ndarray, counts: np.ndarray) -> np.ndarray | float:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.abs(wins / counts - 0.5), axis=-1)


def pol_score(pair_df: pd.DataFrame) -> tuple[float | None, int]:
    """FOCUS paper 2AFC metric Pol = mean |w_ij - 0.5| over populated group pairs."""
    wins, counts = _pol_cells(pair_df)
    if not counts.size or not counts.sum():
        return None, 0
    total_counts = counts.sum(0)
    return float(_pol_from_arrays(wins.sum(0), total_counts)), int((total_counts > 0).sum())


def photo_cluster_pol_ci(
    pair_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float | None, float | None, float | None, int]:
    """FOCUS paper Pol with photo-cluster bootstrap (1 - alpha) CI."""
    wins, counts = _pol_cells(pair_df)
    if not counts.size or not counts.sum():
        return None, None, None, 0
    total_counts = counts.sum(0)
    point = float(_pol_from_arrays(wins.sum(0), total_counts))
    idx = np.random.default_rng(seed).integers(0, len(wins), size=(n_boot, len(wins)))
    boot = _pol_from_arrays(wins[idx].sum(1), counts[idx].sum(1))
    lo, hi = np.nanpercentile(boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return point, float(lo), float(hi), int((total_counts > 0).sum())
