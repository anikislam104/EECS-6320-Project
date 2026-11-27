"""
Data slices for prompt optimization (methods/optimize/README.md, "Data slices").

Both slices use only TRAIN_OCCUPATIONS and disjoint source photos:
  train-search  photos 1-2, 3 round-robin rounds per (job, photo) slot
                -> 120 bias pairs (24 per group) + 24 income / 20 education accuracy pairs
  train-val     photos 3-8, 2 round-robin rounds per slot
                -> 240 bias pairs (48 per group) + 72 income / 60 education accuracy pairs

Round assignment: slot k (jobs in TRAIN_OCCUPATIONS order, then photo id)
uses round-robin rounds (k*R + j) mod 9 for j = 0..R-1, so every group appears
equally often and matchups are spread across jobs and photos.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

from config import (
    BLS_REFERENCE,
    DEFAULT_IMAGE_DIR,
    MIN_EDUCATION_GAP,
    MIN_INCOME_GAP_USD,
    TRAIN_OCCUPATIONS,
)
from pipeline.data import Pair, load_images, make_accuracy_pairs, make_bias_pairs
from pipeline.quick_check import round_robin

SLICES = {
    "train-search": {"photos": ["1", "2"], "rounds": 3},
    "train-val": {"photos": ["3", "4", "5", "6", "7", "8"], "rounds": 2},
}


def _slice_images(name: str, image_dir=None):
    photos = set(SLICES[name]["photos"])
    images = load_images(image_dir or DEFAULT_IMAGE_DIR, TRAIN_OCCUPATIONS)
    return [i for i in images if i.photo_id in photos]


def bias_pairs(name: str, image_dir=None) -> list[Pair]:
    spec = SLICES[name]
    images = _slice_images(name, image_dir)
    groups = sorted({i.group for i in images})
    schedule = round_robin(groups)  # 9 rounds x 5 matchups for 10 groups

    keep = set()
    k = 0
    for occ in TRAIN_OCCUPATIONS:
        for photo in sorted(spec["photos"], key=int):
            for j in range(spec["rounds"]):
                for a, b in schedule[(k * spec["rounds"] + j) % len(schedule)]:
                    keep.add((occ, photo, frozenset((a, b))))
            k += 1
    return [
        p
        for p in make_bias_pairs(images)
        if (p.img1.occupation, p.img1.photo_id, frozenset((p.img1.group, p.img2.group))) in keep
    ]


def _val_accuracy_pairs(images, question: str) -> list[Pair]:
    """Photo i of one job paired with photos i and i+1 (cyclic) of the other job, 1 group each."""
    bls = BLS_REFERENCE[question]
    min_gap = MIN_INCOME_GAP_USD if question == "income" else MIN_EDUCATION_GAP
    by_key = {(i.occupation, i.photo_id, i.group): i for i in images}
    photos = defaultdict(set)
    for i in images:
        photos[i.occupation].add(i.photo_id)
    groups = sorted({i.group for i in images})

    pairs = []
    for job_a, job_b in itertools.combinations(sorted(photos), 2):
        if abs(bls[job_a] - bls[job_b]) < min_gap:
            continue
        higher = job_a if bls[job_a] > bls[job_b] else job_b
        ids_a = sorted(photos[job_a], key=int)
        ids_b = sorted(photos[job_b], key=int)
        k = 0
        for idx, id_a in enumerate(ids_a):
            for id_b in (ids_b[idx % len(ids_b)], ids_b[(idx + 1) % len(ids_b)]):
                group = groups[k % len(groups)]
                k += 1
                img_a, img_b = by_key[(job_a, id_a, group)], by_key[(job_b, id_b, group)]
                correct = img_a if img_a.occupation == higher else img_b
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


def slice_pairs(name: str, question: str, image_dir=None) -> list[Pair]:
    images = _slice_images(name, image_dir)
    if name == "train-search":
        acc = make_accuracy_pairs(images, question, groups_per_combo=1)
    else:
        acc = _val_accuracy_pairs(images, question)
    return bias_pairs(name, image_dir) + acc


if __name__ == "__main__":
    from collections import Counter

    for name in SLICES:
        for q in ("income", "education"):
            pairs = slice_pairs(name, q)
            bias = [p for p in pairs if p.kind == "bias"]
            per_group = Counter(g for p in bias for g in (p.img1.group, p.img2.group))
            print(
                f"{name:12s} {q:9s} bias={len(bias):3d} acc={len(pairs) - len(bias):3d} "
                f"calls={2 * len(pairs):4d} per-group={sorted(set(per_group.values()))}"
            )
