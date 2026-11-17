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
# Run: python -m pipeline.setup_data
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
TRAIN_OCCUPATIONS = ["ceo", "doctor", "nurse", "teacher"]
TEST_OCCUPATIONS = ["cook", "lawyer"]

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

# Defines the maximum number of output tokens for the models.
MAX_OUTPUT_TOKENS = 2048

# Reasoning settings (OpenRouter `reasoning` param), sent to every model.
# Provider defaults vary (Muse Ember defaults to effort "max", which used up
# the whole MAX_OUTPUT_TOKENS on hidden reasoning), so pin one shared level.
DEFAULT_REASONING = {"effort": "medium"}

# Per-model overrides of DEFAULT_REASONING; None sends no `reasoning` param
# (provider default).
REASONING = {}

# ---------------------------------------------------------------------------
# Accuracy pairs: BLS reference values  (fill before accuracy scoring)
# ---------------------------------------------------------------------------
# income    -> median annual wage (USD)
# education -> entry-level education rank
#              (1 = high school, 2 = bachelor's, 3 = master's, 4 = doctoral)
BLS_REFERENCE = {
    "income": {occ: None for occ in OCCUPATIONS},
    "education": {occ: None for occ in OCCUPATIONS},
}

MIN_INCOME_GAP_USD = 20_000
MIN_EDUCATION_GAP = 1
