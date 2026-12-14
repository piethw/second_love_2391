"""Reuse / Recycle model from the 3 uploader answers (condition, pilling, stains).

Train and save it (from the project root):
    uv run python -m second_love_2391.tabular.answers_model
This writes models/answers_model.joblib, the file the API loads.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from second_love_2391.tabular.answers import ANSWERS, NOT_SURE, check_answers, to_answers

# answers_model.py -> tabular -> second_love_2391 -> src -> project root
MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "answers_model.joblib"
THRESHOLD = 0.5   # probability_reuse >= 0.5 -> reuse


def build_answers_model():
    """Each answer becomes 0/1 columns, then a logistic regression (balanced classes)."""
    return Pipeline([
        ("prep", ColumnTransformer([("answers", OneHotEncoder(handle_unknown="ignore"), ANSWERS)])),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def add_not_sure(answers, rate=0.2, seed=42):
    """Randomly replace 20% of the answers with 'not_sure', like real users skipping a question."""
    rng = np.random.default_rng(seed)
    answers = answers.copy()
    for col in ANSWERS:
        answers.loc[rng.random(len(answers)) < rate, col] = NOT_SURE
    return answers


def train_answers_model(train_df):
    """Train on a cleaned train split (output of cleaning.prepare)."""
    X = add_not_sure(to_answers(train_df))
    y = (train_df["target"] == "Reuse").astype(int)   # 1 = Reuse, 0 = Recycle (same as the CNN)
    return build_answers_model().fit(X, y)


def predict_answers(model, condition=NOT_SURE, pilling=NOT_SURE, stains=NOT_SURE):
    """Predict for one upload. A skipped question = 'not_sure'. Raises ValueError on an invalid value."""
    answers = pd.DataFrame([{"condition": condition, "pilling": pilling, "stains": stains}])
    check_answers(answers)
    p = float(model.predict_proba(answers)[0, 1])
    return {"label": "reuse" if p >= THRESHOLD else "recycle", "probability_reuse": round(p, 4)}


def main():
    from datasets import concatenate_datasets
    from second_love_2391.settings import PROJECT_ROOT
    from second_love_2391.tabular.cleaning import prepare
    from second_love_2391.utils import load_data

    # Same garment-level split as the notebooks (Kaggle "second-love-2391-custom-split"):
    # train on train + val, using the filenames in raw_data/custom_split/<split>/meta.csv
    split_dir = PROJECT_ROOT / "raw_data" / "custom_split"
    files = set()
    for split in ["train", "val"]:
        files |= set(pd.read_csv(split_dir / split / "meta.csv")["filename"])

    ds = load_data(make_copy=False)
    full = concatenate_datasets([ds["train"], ds["test"]])   # old Hugging Face split -> one pool
    train_df = prepare(full.filter(lambda f: f in files, input_columns="filename"))
    model = train_answers_model(train_df)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH} (scikit-learn {sklearn.__version__})")
    print("Check:", predict_answers(model, "good", "none", "none"))


if __name__ == "__main__":
    main()
