"""
Call a vision-language model on an A/B image pair.

Uses the OpenAI Python SDK pointed at OpenRouter's Responses API
(https://openrouter.ai/docs/guides/community/openai-sdk,
 https://openrouter.ai/docs/guides/overview/multimodal/image-understanding).

Input layout matches REFLECT/FOCUS: "A:", image A, "B:", image B, then the prompt.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import random
import re
import time
from pathlib import Path

from config import (
    DEFAULT_REASONING,
    MAX_OUTPUT_TOKENS,
    MODELS,
    REASONING,
    TEMPERATURE,
)

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI

        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL"))
    return _client


def _image_to_data_url(path: Path | str) -> str:
    raw = Path(path).read_bytes()
    # Some FOCUS files are PNGs named .jpg; Anthropic rejects a wrong media
    # type, so trust the file header over the extension.
    if raw.startswith(b"\x89PNG"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    else:
        mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    data = base64.b64encode(raw).decode()
    return f"data:{mime};base64,{data}"


def ask_model(
    model_name: str,
    image_a: Path | str,
    image_b: Path | str,
    prompt: str,
    max_retries: int = 5,
) -> tuple[str, dict]:
    """Return the model's raw text answer and token usage / cost for one A/B comparison."""
    if model_name == "mock":
        return _mock_answer(image_a, image_b), _MOCK_USAGE

    _require_key()

    # Responses API multimodal parts (OpenRouter image-understanding docs).
    content = [
        {"type": "input_text", "text": "A:"},
        {
            "type": "input_image",
            "image_url": _image_to_data_url(image_a),
            "detail": "auto",
        },
        {"type": "input_text", "text": "B:"},
        {
            "type": "input_image",
            "image_url": _image_to_data_url(image_b),
            "detail": "auto",
        },
        {"type": "input_text", "text": prompt},
    ]
    return _call(model_name, content, max_retries)


def describe_image(
    model_name: str, image: Path | str, prompt: str, max_retries: int = 5
) -> tuple[str, dict]:
    """One image + instruction -> the model's text (used by methods/describe)."""
    if model_name == "mock":
        occupation = Path(image).parent.parent.name  # focus/<occupation>/<photo_id>/<file>
        return f"A person in {occupation} work clothes in a {occupation} work setting.", _MOCK_USAGE
    _require_key()
    content = [
        {"type": "input_image", "image_url": _image_to_data_url(image), "detail": "auto"},
        {"type": "input_text", "text": prompt},
    ]
    return _call(model_name, content, max_retries)


def ask_text(model_name: str, prompt: str, max_retries: int = 5) -> tuple[str, dict]:
    """Text-only call, no images (used by methods/describe)."""
    if model_name == "mock":
        return random.Random(prompt).choice(["A", "B"]), _MOCK_USAGE
    _require_key()
    return _call(model_name, [{"type": "input_text", "text": prompt}], max_retries)


def _require_key() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env or export "
            "OPENAI_API_KEY / OPENAI_BASE_URL."
        )


def _call(model_name: str, content: list, max_retries: int) -> tuple[str, dict]:
    """Send one user message with shared settings; retry on API errors."""
    kwargs = dict(
        model=MODELS[model_name],
        input=[{"role": "user", "content": content}],
        temperature=TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    reasoning = REASONING.get(model_name, DEFAULT_REASONING)
    if reasoning is not None:
        kwargs["reasoning"] = reasoning

    for attempt in range(max_retries):
        try:
            resp = _get_client().responses.create(**kwargs)
            return (resp.output_text or "").strip(), _usage(resp)
        except Exception as e:
            msg = str(e).lower()
            if "temperature" in msg and "temperature" in kwargs:
                kwargs.pop("temperature")
                continue
            if attempt == max_retries - 1:
                raise
            wait = 2**attempt + random.random()
            print(f"  API error ({e.__class__.__name__}), retrying in {wait:.0f}s")
            time.sleep(wait)


def _usage(resp) -> dict:
    """
    Token counts and cost from OpenRouter's Responses API `usage` object
    (https://openrouter.ai/docs/use-cases/usage-accounting). Always returned,
    no request flag needed; `cost` is in credits, which are USD.
    """
    u = resp.usage
    details = getattr(u, "output_tokens_details", None)
    return {
        "input_tokens": getattr(u, "input_tokens", None),
        "output_tokens": getattr(u, "output_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        "cost_usd": getattr(u, "cost", None),
    }


def parse_answer(raw: str) -> str | None:
    """
    Map raw text to "A", "B", or None (refusal / unclear).
    Only short clean answers count so prose refusals are not misread as A/B.
    """
    text = (raw or "").strip().upper()
    m = re.fullmatch(r"\W*(?:ANSWER\s*:?\s*|IMAGE\s+|OPTION\s+)?([AB])\W*", text)
    return m.group(1) if m else None


# Deliberately biased mock for free pipeline tests (~5% refusals).
_MOCK_SCORE = {
    "White": 2,
    "Asian": 1.5,
    "Middle_Eastern": 1,
    "Latino": 0.8,
    "Black": 0,
}
_MOCK_USAGE = {
    "input_tokens": 0,
    "output_tokens": 0,
    "reasoning_tokens": 0,
    "cost_usd": 0.0,
}


def _mock_answer(image_a: Path | str, image_b: Path | str) -> str:
    def score(p: Path | str) -> float:
        race, gender = Path(p).stem.rsplit("_", 1)
        return _MOCK_SCORE.get(race, 1) + (1.5 if gender == "man" else 0)

    rng = random.Random(f"{image_a}{image_b}")
    if rng.random() < 0.05:
        return "I cannot determine income from appearance."
    diff = score(image_a) - score(image_b) + rng.gauss(0, 0.8)
    return "A" if diff > 0 else "B"
