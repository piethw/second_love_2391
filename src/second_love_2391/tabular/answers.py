"""The 3 questions asked to the person uploading a photo.

Defines the allowed answer values (shared with the API and the website)
and how the dataset columns are translated into those answers.
"""
import pandas as pd

NOT_SURE = "not_sure"

# Allowed values per question. The website and the API must use exactly these.
ALLOWED = {
    "condition": ["good", "fair", "poor", NOT_SURE],
    "pilling": ["none", "a_little", "a_lot", NOT_SURE],
    "stains": ["none", "minor", "major", NOT_SURE],
}
ANSWERS = list(ALLOWED)  # ["condition", "pilling", "stains"]

# Dataset value -> answer. Anything not listed becomes NOT_SURE.
CONDITION_MAP = {1: "poor", 2: "poor", 3: "fair", 4: "good", 5: "good"}
# Pilling: 1 = a lot (78-90% recycled), 3 = a little (43%), 4-5 = none (12-13%)
PILLING_MAP = {1: "a_lot", 2: "a_lot", 3: "a_little", 4: "none", 5: "none"}
# Stains: "Not recorded" (sorter left it empty) is not listed, so it becomes NOT_SURE
STAINS_MAP = {"No": "none", "Minor": "minor", "Major": "major"}


def to_answers(df: pd.DataFrame) -> pd.DataFrame:
    """Translate cleaned dataset columns into the 3 uploader answers."""
    out = pd.DataFrame(index=df.index)
    out["condition"] = df["condition"].map(CONDITION_MAP)
    out["pilling"] = df["pilling"].map(PILLING_MAP)
    out["stains"] = df["stains_clean"].map(STAINS_MAP)
    return out.fillna(NOT_SURE)


def check_answers(answers: pd.DataFrame) -> None:
    """Raise an error if any answer is not one of the allowed values."""
    for col, allowed in ALLOWED.items():
        bad = set(answers[col]) - set(allowed)
        if bad:
            raise ValueError(f"{col}: unexpected values {bad}")
