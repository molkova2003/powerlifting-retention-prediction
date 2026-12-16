"""Shared paths, feature definitions, and experiment settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = DATA / "openipf-2026-11-21-fb43e52f.csv"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

SEED = 42
TEST_FRACTION = 0.20
N_FOLDS = 5
START_DATE = "2022-01-01"
RETURN_DAYS = 730
TARGET = "return_24m"
GROUP = "lifter_id"
THRESHOLD = 0.5

NUMERIC = [
    "Age", "BodyweightKg", "Dots", "attempt_success_rate",
    "prior_meet_count", "days_since_previous_meet", "previous_best_dots",
    "days_since_first_meet",
]
CATEGORICAL = ["Sex", "Place", "Federation", "MeetCountry", "international_meet"]
FEATURES = NUMERIC + CATEGORICAL
AUXILIARY = ["WeightClassKg", "TotalKg", "previous_bodyweight"]
ATTEMPTS = [
    f"{lift}{attempt}Kg"
    for lift in ("Squat", "Bench", "Deadlift")
    for attempt in (1, 2, 3)
]
SCORING = {metric: metric for metric in (
    "accuracy", "balanced_accuracy", "f1", "precision", "recall", "roc_auc"
)}
