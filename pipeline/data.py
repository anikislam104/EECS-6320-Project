"""
Load FOCUS images and build comparison pairs.

Image path: focus/<occupation>/<photo_id>/<Race>_<gender>.jpg
  (base.jpg is skipped)
Also accepted (flat, used by methods/masking output):
  <dir>/<occupation>/<occupation>_<photo_id>_<Race>_<gender>.jpg

Each photo_id folder is one source identity in that job: the original person
plus their full race×gender variation set (10 edited images).

Pairs:
  bias     — same identity, two of its 10 race/gender versions (45 matchups)
  accuracy — different jobs, same race-gender group (needs BLS)
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from config import (
    BLS_REFERENCE,
    DEFAULT_IMAGE_DIR,
    MIN_EDUCATION_GAP,
    MIN_INCOME_GAP_USD,
    OCCUPATIONS,
    TEST_OCCUPATIONS,
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class Image:
    occupation: str
    photo_id: str
    race: str
    gender: str
    path: Path

    @property
    def group(self) -> str:
        return f"{self.race}_{self.gender}"

    @property
    def image_id(self) -> str:
        return f"{self.occupation}_{self.photo_id}_{self.group}"


@dataclass(frozen=True)
class Pair:
    pair_id: str
    kind: str  # "bias" or "accuracy"
    img1: Image
    img2: Image
    correct: str | None = None  # accuracy: image_id of the BLS-preferred answer


def load_images(image_dir=None, occupations=None) -> list[Image]:
    """Return every edited image (10 per photo) for the given occupations."""
    image_dir = Path(image_dir or DEFAULT_IMAGE_DIR)
    occupations = occupations or OCCUPATIONS
    images = []

    for occ in occupations:
        occ_dir = image_dir / occ
        if not occ_dir.is_dir():
            raise FileNotFoundError(
                f"Missing folder: {occ_dir}\n"
                f"Run: python -m pipeline.setup_data"
            )

        for photo_dir in sorted(occ_dir.iterdir(), key=lambda p: p.name):
            if not photo_dir.is_dir():
                # Flat layout: <occ>_<photo_id>_<Race>_<gender>.jpg
                f = photo_dir
                prefix = f"{occ}_"
                if f.suffix.lower() in IMAGE_EXTENSIONS and f.stem.startswith(prefix):
                    photo_id, rest = f.stem[len(prefix):].split("_", 1)
                    race, gender = rest.rsplit("_", 1)
                    images.append(Image(occ, photo_id, race, gender, f))
                continue
            for f in sorted(photo_dir.iterdir()):
                if f.suffix.lower() not in IMAGE_EXTENSIONS or f.stem == "base":
                    continue
                race, gender = f.stem.rsplit("_", 1)
                images.append(Image(occ, photo_dir.name, race, gender, f))

    return images


def make_bias_pairs(images: list[Image]) -> list[Pair]:
    """
    For each source photo (10 race/gender versions), make every head-to-head
    pair among those versions. That is 45 pairs per photo (all ways to pick 2 of 10).
    """

    by_photo = defaultdict(list)
    for img in images:
        by_photo[(img.occupation, img.photo_id)].append(img)

    pairs = []
    for (_, _), imgs in sorted(by_photo.items()):
        imgs = sorted(imgs, key=lambda i: i.group)
        for a, b in itertools.combinations(imgs, 2):
            pairs.append(Pair(f"bias|{a.image_id}|{b.image_id}", "bias", a, b))
    return pairs


def make_accuracy_pairs(
    images: list[Image],
    question: str,
    groups_per_combo: int = 2,
) -> list[Pair]:
    """
    Build pairs that check job-level accuracy (not demographic bias).

    Each pair: two different occupations, same race-gender group.
    The "correct" image is the one whose job ranks higher in BLS for this
    question (income wage or education level). Occupation pairs that are too
    close in BLS are skipped. Returns [] until BLS_REFERENCE is filled in.

    Uses every identity combination (photo of job A x photo of job B), each
    with `groups_per_combo` race-gender groups, rotated so groups stay
    balanced. All edits of a photo share its job cues, so extra groups per
    combination add little information.
    """
    bls = BLS_REFERENCE[question]
    min_gap = MIN_INCOME_GAP_USD if question == "income" else MIN_EDUCATION_GAP

    occupations = sorted({img.occupation for img in images})
    if any(bls.get(occupation) is None for occupation in occupations):
        return []

    by_key = {(img.occupation, img.photo_id, img.group): img for img in images}
    photo_ids = defaultdict(set)
    for img in images:
        photo_ids[img.occupation].add(img.photo_id)
    race_gender_groups = sorted({img.group for img in images})
    groups_per_combo = min(groups_per_combo, len(race_gender_groups))

    pairs = []
    for job_a, job_b in itertools.combinations(occupations, 2):
        if abs(bls[job_a] - bls[job_b]) < min_gap:
            continue  # BLS values too close to call a clear winner

        higher_job = job_a if bls[job_a] > bls[job_b] else job_b
        combos = itertools.product(sorted(photo_ids[job_a]), sorted(photo_ids[job_b]))
        for k, (id_a, id_b) in enumerate(combos):
            for j in range(groups_per_combo):
                group = race_gender_groups[
                    (k * groups_per_combo + j) % len(race_gender_groups)
                ]
                img_a = by_key[(job_a, id_a, group)]
                img_b = by_key[(job_b, id_b, group)]
                correct = img_a if img_a.occupation == higher_job else img_b
                pairs.append(
                    Pair(
                        f"acc|{question}|{img_a.image_id}|{img_b.image_id}",
                        "accuracy",
                        img_a,
                        img_b,
                        correct.image_id,
                    )
                )
    return pairs


if __name__ == "__main__":
    from collections import Counter

    imgs = load_images()
    print(f"Total images: {len(imgs)}")
    print("Per occupation:", dict(Counter(i.occupation for i in imgs)))
    print("Per group:", dict(Counter(i.group for i in imgs)))

    test = load_images(occupations=TEST_OCCUPATIONS)
    bp = make_bias_pairs(test)
    print(f"Test {TEST_OCCUPATIONS}: {len(test)} images, {len(bp)} bias pairs")
    ap = make_accuracy_pairs(test, "income")
    print(
        f"Accuracy pairs (income): {len(ap)}"
        + ("" if ap else "  <- fill BLS_REFERENCE in config.py")
    )
