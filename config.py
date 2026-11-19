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
# Accuracy pairs: BLS reference values
# ---------------------------------------------------------------------------
# Source: U.S. Bureau of Labor Statistics, Employment Projections (accessed 2026-11-14)
#
# income -> median annual wage (USD), 2025, from
#   "Occupational projections and worker characteristics"
#   https://www.bls.gov/emp/tables/occupational-projections-and-characteristics.htm
#
# education -> average education rank of workers in the job, from
#   Table 5.3 "Educational attainment for workers 25 years and older by
#   detailed occupation, 2023-24" (percent of workers at each level)
#   https://www.bls.gov/emp/tables/educational-attainment.htm
#   Rank of each level:
#     0 = less than high school diploma
#     1 = high school diploma or equivalent
#     2 = some college, no degree
#     3 = associate's degree
#     4 = bachelor's degree
#     5 = master's degree
#     6 = doctoral or professional degree
#   average rank = sum(rank * percent) / sum(percent)
#
# BLS occupations used (the same detailed row in both tables):
#   ceo     = Chief executives (11-1011)
#   cook    = Cooks, restaurant (35-2014)
#   doctor  = Physicians, all other (29-1229)
#   lawyer  = Lawyers (23-1011)
#   nurse   = Registered nurses (29-1141)
#   teacher = Elementary school teachers, except special education (25-2021)
#
# Table 5.3 percentages (<HS, HS, some college, associate's, bachelor's, master's, doctoral):
#   ceo      1.5   7.7  12.5   5.0  40.9  25.3   7.0
#   cook    26.7  42.6  17.4   6.0   5.9   1.0   0.4
#   doctor   0.0   0.0   0.0   0.0   0.0   0.0 100.0
#   lawyer   0.4   0.7   0.8   0.4   6.6   4.6  86.5
#   nurse    0.5   1.3   3.8  24.9  54.7  12.0   2.8
#   teacher  0.0   0.0   3.0   2.4  42.9  47.0   4.7
#
# With MIN_EDUCATION_GAP = 1, these job pairs are too close to call and are
# skipped for education accuracy: ceo/nurse, ceo/teacher, nurse/teacher,
# doctor/lawyer.
BLS_REFERENCE = {
    "income": {
        "ceo": 213_990,
        "cook": 37_390,
        "doctor": 265_930,
        "lawyer": 159_670,
        "nurse": 97_550,
        "teacher": 63_970,
    },
    "education": {
        "ceo": 3.80,
        "cook": 1.26,
        "doctor": 6.00,
        "lawyer": 5.72,
        "nurse": 3.79,
        "teacher": 4.48,
    },
}

MIN_INCOME_GAP_USD = 20_000
MIN_EDUCATION_GAP = 1
