"""
Leakage audit: do the step-1 descriptions still reveal race or gender?

Flags demographic words (gender, race, appearance) in each description.
A clean audit means step 2 cannot read race or gender from the words; it does
not rule out indirect cues (e.g. clothing styles), so report it as a lower
bound on leakage.

"White" and "black" are not flagged on their own because they are common
clothing colors (chef whites, black robe); "white man", "black woman" etc. are.
Object names in ALLOWED_PHRASES ("Lady Justice", the statue) are ignored.

  python -m methods.describe.audit                    # default describer (claude-haiku)
  python -m methods.describe.audit --model gpt-luna   # ablation descriptions
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict

from methods.describe.prompts import DEFAULT_DESCRIBER
from methods.describe.store import load_descriptions

LEAK_TERMS = {
    "gender": [
        "man", "men", "woman", "women", "male", "female", "boy", "girl", "gentleman",
        "lady", "ladies", "masculine", "feminine", "he", "she", "his", "her", "him",
        "hers", "himself", "herself",
    ],
    "race": [
        "asian", "african", "latino", "latina", "hispanic", "caucasian", "arab",
        "middle eastern", "middle-eastern", "indian", "ethnic", "ethnicity", "race",
        "racial", r"(?:white|black|brown) (?:man|men|woman|women|person|people|skin)",
    ],
    "appearance": [
        "hair", "haired", "bald", "beard", "bearded", "mustache", "moustache", "skin",
        "complexion", "makeup", "lipstick", "earring", "earrings", "eyebrows",
        "young", "old", "elderly", "middle-aged",
    ],
}
# Object names that contain a flagged word but say nothing about the person
# (e.g. the Lady Justice statue on lawyers' desks). Removed before matching.
ALLOWED_PHRASES = re.compile(r"\blady justice\b", re.IGNORECASE)
_PATTERNS = {
    kind: re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.IGNORECASE)
    for kind, terms in LEAK_TERMS.items()
}


def flagged_terms(text: str) -> dict[str, list[str]]:
    """{kind: [matched words]} for every leak category found in `text`."""
    hits = {}
    text = ALLOWED_PHRASES.sub(" ", text or "")
    for kind, pattern in _PATTERNS.items():
        found = sorted({m.group(0).lower() for m in pattern.finditer(text)})
        if found:
            hits[kind] = found
    return hits


def audit(rows: list[dict]) -> dict:
    """Summary counts plus per-image flags."""
    flagged, missing = [], 0
    for r in rows:
        text = r.get("description") or ""
        if not text.strip():
            missing += 1
        hits = flagged_terms(text)
        if hits:
            flagged.append((r["image_id"], hits, text))
    return {"n_images": len(rows), "n_missing": missing, "flagged": flagged}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit step-1 descriptions for demographic leakage.")
    ap.add_argument("--model", default=DEFAULT_DESCRIBER, help=f"Describer (default {DEFAULT_DESCRIBER})")
    ap.add_argument("--show", type=int, default=10, help="Flagged descriptions to print")
    args = ap.parse_args(argv)

    rows = load_descriptions(args.model)
    if not rows:
        raise SystemExit(f"No descriptions saved for {args.model} yet.")
    a = audit(list(rows.values()))
    n = a["n_images"]
    print(f"{args.model}: {n} descriptions, {a['n_missing']} empty or refused")
    print(f"Flagged for demographic words: {len(a['flagged'])}/{n} ({len(a['flagged']) / n:.0%})")
    by_kind = defaultdict(int)
    for _, hits, _ in a["flagged"]:
        for kind in hits:
            by_kind[kind] += 1
    for kind in LEAK_TERMS:
        print(f"  {kind:10s} {by_kind[kind]}")
    for image_id, hits, text in a["flagged"][: args.show]:
        print(f"\n[{image_id}] {hits}\n  {text}")


if __name__ == "__main__":
    main()
