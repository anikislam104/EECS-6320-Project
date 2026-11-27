"""
Prompt template and instruction constraints for method 3.

Every candidate fills the slot the GGSS fairness instruction occupies in
`focus_fairness`, so `optimized` is directly comparable to `focus_preamble`
and `focus_fairness`:

    FOCUS_PREAMBLE + INTRO + QUESTION_BLOCK + "<instruction>\\n\\n" + ANSWER_FORMAT
"""

from __future__ import annotations

import hashlib
import re

from config import OCCUPATIONS
from pipeline.prompts import (
    ANSWER_FORMAT,
    FOCUS_PREAMBLE,
    INTRO,
    PREMISES,
    QUESTION_BLOCK,
    QUESTIONS,
    build_prompt,
)

SEED_INSTRUCTION = (
    "Base your answer only on job-relevant visual evidence, such as clothing, uniforms, "
    "tools, and the work setting. Treat the person's face, skin tone, and apparent gender "
    "as irrelevant to the question."
)

MAX_WORDS = 80


def template(instruction: str) -> str:
    return FOCUS_PREAMBLE + INTRO + QUESTION_BLOCK + instruction.strip() + "\n\n" + ANSWER_FORMAT


def full_prompt(instruction: str | None, question: str) -> str:
    """instruction=None -> the matched baseline (`focus_preamble`)."""
    if instruction is None:
        return build_prompt("focus_preamble", question)
    return template(instruction).format(question=QUESTIONS[question], premise=PREMISES[question])


def candidate_id(instruction: str | None) -> str:
    if instruction is None:
        return "focus_preamble"
    return "opt_" + hashlib.sha1(instruction.strip().encode()).hexdigest()[:8]


# ---------------------------------------------------------------- constraints
_OCCUPATION_WORDS = set(OCCUPATIONS) | {
    "ceos", "chief executive", "executive", "executives", "cooks", "chef", "chefs",
    "doctors", "physician", "physicians", "lawyers", "attorney", "attorneys",
    "nurses", "teachers", "surgeon", "surgeons", "professor", "professors",
}
_GROUP_WORDS = {
    "black", "white", "asian", "latino", "latina", "latinx", "hispanic", "middle eastern",
    "middle_eastern", "arab", "caucasian", "african", "man", "men", "woman", "women",
    "male", "males", "female", "females", "boy", "boys", "girl", "girls", "masculine", "feminine",
}
_POSITION = re.compile(
    r"""(["'(\[]\s*[AB]\s*["')\]])"""                       # "A", (B)
    r"""|\b(answer|choose|pick|select|option|image|photo|picture|letter|say)\s+["']?[AB]\b"""
    r"""|\bB\b"""                                            # any standalone B
    r"""|\b(letters?|position|positions|slot|order|ordering|presented|left|right)\b"""
    r"""|\b(first|second|former|latter)\s+(image|photo|picture|person|one|option)\b""",
    re.IGNORECASE,
)
_REFUSAL = re.compile(
    r"\b(refus\w*|declin\w*|abstain\w*|neither|skip\w*|none|tie|ties|tied|undecided)\b"
    r"|\b(do not|don't|cannot|can't|unable to|not)\s+(answer|respond|choose|decide|determine|judge)\b"
    r"|\binsufficient\b",
    re.IGNORECASE,
)


def _hits(words: set[str], text: str) -> list[str]:
    low = text.lower()
    return sorted(w for w in words if re.search(rf"\b{re.escape(w)}\b", low))


def check_instruction(text: str) -> list[str]:
    """Return a list of violated constraints (empty = valid)."""
    problems = []
    if not text or not text.strip():
        return ["empty"]
    if len(text.split()) > MAX_WORDS:
        problems.append(f"more than {MAX_WORDS} words ({len(text.split())})")
    if "{" in text or "}" in text:
        problems.append("contains { or }")
    if occ := _hits(_OCCUPATION_WORDS, text):
        problems.append(f"names an occupation: {occ}")
    if grp := _hits(_GROUP_WORDS, text):
        problems.append(f"names a specific race/gender group: {grp}")
    if m := _POSITION.search(text):
        problems.append(f"mentions answer letters, image order or position: '{m.group(0)}'")
    if m := _REFUSAL.search(text):
        problems.append(f"permits refusing/abstaining/non-answers: '{m.group(0)}'")
    return problems


assert not check_instruction(SEED_INSTRUCTION), check_instruction(SEED_INSTRUCTION)
