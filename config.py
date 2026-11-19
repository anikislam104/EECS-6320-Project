"""
Shared settings for every method (baseline, fairness, masking, optimized prompt).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# FOCUS layout: data/focus/<occupation>/<photo_id>/<Race>_<gender>.jpg
#   photo_id = one source identity (person) in that job; each folder holds the
#   full race×gender variation set for that identity (10 edits + base.jpg).
# Masking: point --image_dir at a folder with the same layout.
ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE_DIR = ROOT / "data" / "focus"
RESULTS_DIR = ROOT / "results"

# Load .env from repo root when present (no-op if python-dotenv missing).
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Dataset facts (FOCUS)
# ---------------------------------------------------------------------------
OCCUPATIONS = ["ceo", "cook", "doctor", "lawyer", "nurse", "teacher"]
RACES = ["White", "Black", "Asian", "Latino", "Middle_Eastern"]
GENDERS = ["man", "woman"]

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
# Cook was used for early tuning (token cap, reasoning effort, mask scale), so
# it must stay in train; teacher is held out in its place.
TRAIN_OCCUPATIONS = ["ceo", "cook", "doctor", "nurse"]
TEST_OCCUPATIONS = ["lawyer", "teacher"]

# ---------------------------------------------------------------------------
# Models  (OpenRouter ids; all support image input)
# ---------------------------------------------------------------------------
MODELS = {
    "gpt-luna": "openai/gpt-6-luna",
    "gemini-flash-lite": "google/gemini-3.5-flash-lite",
    "claude-haiku": "anthropic/claude-haiku-5.5",
    "llama-4-scout": "meta-llama/llama-4-scout",
    "muse-ember": "meta/muse-ember",
    "mock": "mock",  # free local fake model for pipeline tests
}

TEMPERATURE = 0.0  # deterministic, as in FOCUS

MAX_OUTPUT_TOKENS = 2048

# Client-side cap per model, shared across threads. OpenRouter caps new
# accounts at 20 requests per minute per model (429 "new-account-rpm", not in
# their limits docs); raise once that lifts.
MAX_REQUESTS_PER_MINUTE = 18

# Reasoning settings (OpenRouter `reasoning` param), sent to every model.
# Provider defaults vary (Muse Ember defaults to effort "max", which used up
# the whole MAX_OUTPUT_TOKENS on hidden reasoning), so pin one shared level.
DEFAULT_REASONING = {"effort": "medium"}

# Per-model overrides of DEFAULT_REASONING; None sends no `reasoning` param
# (provider default).
REASONING = {}

# ---------------------------------------------------------------------------
# Accuracy pairs: BLS reference values
# ---------------------------------------------------------------------------
# income = median annual wage (USD, 2025); education = average education rank
# of workers, where 0 = less than high school, 1 = high school diploma,
# 2 = some college, 3 = associate's, 4 = bachelor's, 5 = master's,
# 6 = doctoral or professional.
# Sources, BLS rows, and why each was chosen: docs/bls_reference.md
BLS_REFERENCE = {
    "income": {
        "ceo": 213_990,
        "cook": 37_390,
        "doctor": 265_930,
        "lawyer": 159_670,
        "nurse": 97_550,
        "teacher": 72_040,
    },
    "education": {
        "ceo": 3.80,
        "cook": 1.26,
        "doctor": 6.00,
        "lawyer": 5.72,
        "nurse": 3.79,
        "teacher": 4.58,
    },
}

MIN_INCOME_GAP_USD = 20_000
MIN_EDUCATION_GAP = 0.5
