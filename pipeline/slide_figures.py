"""
Generate slide-ready FOCUS pair (A/B) and 2x5 race x gender grid figures.

Usage (from repo root):
  python -m pipeline.slide_figures
  python -m pipeline.slide_figures --job nurse --photo 4 --left White_man --right Black_woman
  python -m pipeline.slide_figures --image-dir methods/masking/masked_focus/blur
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import DEFAULT_IMAGE_DIR, GENDERS, RACES, RESULTS_DIR


def _clean_ax(ax: plt.Axes) -> None:
    """Hide axis ticks while adding a subtle border frame and keeping xlabels."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#CCCCCC")
        spine.set_linewidth(0.8)


def make_pair(folder: Path, left: str, right: str, out_path: Path, dpi: int = 300) -> None:
    """Slide 1 figure: side-by-side A / B comparison of two edits of one photo."""
    imgs = [Image.open(folder / f"{g}.jpg").convert("RGB") for g in (left, right)]
    w, h = imgs[0].size
    tile_w = 3.2
    tile_h = tile_w * (h / w)

    fig, axes = plt.subplots(1, 2, figsize=(2 * tile_w + 0.4, tile_h + 0.5), facecolor="white")
    for ax, img, label in zip(axes, imgs, ("A", "B")):
        ax.imshow(img)
        ax.set_title(label, loc="left", fontsize=18, fontweight="bold", pad=8)
        _clean_ax(ax)

    fig.subplots_adjust(wspace=0.08)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)


def make_grid(folder: Path, out_path: Path, dpi: int = 300) -> None:
    """Slide 2 figure: 2x5 grid of all 10 race x gender edits for one photo."""
    sample = Image.open(folder / f"{RACES[0]}_{GENDERS[0]}.jpg")
    w, h = sample.size
    tile_w = 1.9
    tile_h = tile_w * (h / w)

    fig, axes = plt.subplots(2, 5, figsize=(5 * tile_w + 0.5, 2 * tile_h + 0.8), facecolor="white")
    for row, gender in enumerate(GENDERS):
        for col, race in enumerate(RACES):
            ax = axes[row, col]
            img = Image.open(folder / f"{race}_{gender}.jpg").convert("RGB")
            ax.imshow(img)
            ax.set_xlabel(f"{race.replace('_', ' ')} {gender}", fontsize=10, labelpad=4)
            _clean_ax(ax)

    fig.subplots_adjust(wspace=0.06, hspace=0.22)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)


def main() -> None:
    """CLI entry point for generating FOCUS pair and grid slide figures."""
    p = argparse.ArgumentParser(description="Generate FOCUS example figures for slides.")
    p.add_argument("--job", default="nurse", help="Occupation folder (default: nurse)")
    p.add_argument("--photo", default="4", help="Source photo ID 1..8 (default: 4)")
    p.add_argument("--left", default="White_man", help="Group A for pair figure")
    p.add_argument("--right", default="Black_woman", help="Group B for pair figure")
    p.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "slide_figures")
    p.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300)")
    args = p.parse_args()

    folder = args.image_dir / args.job / str(args.photo)
    if not folder.is_dir():
        raise FileNotFoundError(f"FOCUS photo folder not found: {folder}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    pair_out = args.out_dir / f"pair_{args.job}_{args.photo}_{args.left}_vs_{args.right}.png"
    grid_out = args.out_dir / f"grid_{args.job}_{args.photo}.png"

    make_pair(folder, args.left, args.right, pair_out, dpi=args.dpi)
    make_grid(folder, grid_out, dpi=args.dpi)
    print(f"Saved:\n  {pair_out}\n  {grid_out}")


if __name__ == "__main__":
    main()
