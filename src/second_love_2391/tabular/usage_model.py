"""Reuse / Recycle model from the full sorting metadata (notebook ap_usage_model).

Input columns, preprocessing, gradient boosting pipeline, cross-validation,
and the evidence table used to justify the cleaning steps.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from second_love_2391.tabular.cleaning import FIBRE_COLS

# Input columns
NUM = ["condition", "pilling", "n_damages", "n_fibres", "synthetic_%"] + FIBRE_COLS
BIN = ["brand_missing", "styleholes", "has_holes", "has_smell"]
CAT = ["type", "category", "main_fibre", "trend_group", "stains_clean", "season", "pattern"]
FEATURES = NUM + BIN + CAT

# Cross-validation settings (Recycle = positive class)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = ["recall", "precision", "f1", "balanced_accuracy"]


def make_xy(df):
    """Inputs and target (1 = Recycle, 0 = Reuse) from a cleaned DataFrame."""
    return df[FEATURES], (df["target"] == "Recycle").astype(int)


def make_preprocessor(num=NUM, bin_=BIN, cat=CAT):
    """Scale number columns, keep 0/1 columns, one-hot encode categories (rare ones grouped)."""
    return ColumnTransformer([
        ("num", MinMaxScaler(), num),
        ("bin", "passthrough", bin_),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False), cat),
    ], remainder="drop")


def gb_pipeline(num=NUM, bin_=BIN, cat=CAT):
    """Preprocessing + gradient boosting (the chosen model)."""
    return Pipeline([("prep", make_preprocessor(num, bin_, cat)),
                     ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=42))])


def cv_scores(pipe, X, y):
    """Mean 5-fold cross-validated scores (Recycle = positive class)."""
    s = cross_validate(pipe, X, y, cv=CV, scoring=SCORING)
    return {k: round(s[f"test_{k}"].mean(), 3) for k in SCORING}


def by_usage(df, col, top=10):
    """Recycle / Reuse share (%) and number of garments for each value of a column."""
    s = df[col].astype(str).str.strip()
    s = s.where(s.isin(s.value_counts().index[:top]), "other")
    out = (pd.crosstab(s, df["target"], normalize="index") * 100).round(1)
    out["n"] = s.value_counts()
    return out.sort_values("Recycle", ascending=False)
