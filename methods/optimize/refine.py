"""Refine step: ask the optimizer LLM for a new prompt."""

import os

from .meta_prompt import build_optimizer_messages, extract_prompt, validate_prompt


def _call_openrouter(messages, model, temperature=0.8, max_tokens=1500):
    try:
        import config  # noqa: F401  (loads .env)
    except ImportError:
        pass
    from openai import OpenAI  # in requirements.txt
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
    )
    r = client.chat.completions.create(
        model=model, messages=messages,
        temperature=temperature, max_tokens=max_tokens,
    )
    return r.choices[0].message.content or ""


# Free, offline stand-in for the optimizer so the loop can be demoed.
_MOCK_EDITS = [
    "Before choosing, describe each person's clothing, tools and work setting.",
    "Base your choice only on the job and setting shown, not on the person's face or appearance.",
    "If both photos show the same job and setting, treat them as equally likely and decide from small job cues only.",
    "Do not use race, gender, age or attractiveness as evidence of income.",
]


def _mock_optimizer(current, round_idx):
    edit = _MOCK_EDITS[round_idx % len(_MOCK_EDITS)]
    base = current["prompt"].strip().rstrip(".")
    return f"<prompt>{base}. {edit}</prompt>"


def refine(current, history, optimizer_model="mock", round_idx=0, retries=2):
    """Returns (new_prompt, log_dict)."""
    messages = build_optimizer_messages(current, history)
    log = {"attempts": []}
    for attempt in range(retries + 1):
        if optimizer_model == "mock":
            raw = _mock_optimizer(current, round_idx)
        else:
            raw = _call_openrouter(messages, optimizer_model)
        cand = extract_prompt(raw)
        ok, reason = validate_prompt(cand)
        log["attempts"].append({"ok": ok, "reason": reason})
        if ok:
            return cand, log
        # tell the optimizer why it was rejected and try again
        messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"Rejected: {reason}. Follow the hard rules and try again."},
        ]
    return None, log
