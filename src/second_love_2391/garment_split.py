"""Keep the photos of one garment together when splitting the image data.

Every garment in the Wargön dataset has two photos, front and back, taken at the
same second. Their file names differ only by the view prefix:
    front_2023_09_13_05_18_15.png  and  back_2023_09_13_05_18_15.png
So the timestamp identifies the garment.
"""
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

VIEW_PREFIX = re.compile(r"^(front|back)_")
EXPORT_SUFFIX = re.compile(r"__\d+$")   # Kaggle export adds "__<index>" to the file name


def garment_id(filename):
    """Garment identifier of a photo: 'front_2023_09_13_05_18_15.png' -> '2023_09_13_05_18_15'."""
    stem = EXPORT_SUFFIX.sub("", Path(str(filename)).stem)
    return VIEW_PREFIX.sub("", stem)


def seen_in_train(df, split_col="split", id_col="garment_id"):
    """For each photo: True if it is NOT in train but another photo of the same garment is."""
    train_garments = set(df.loc[df[split_col] == "train", id_col])
    return (df[split_col] != "train") & df[id_col].isin(train_garments)


def leakage(df, split_col="split", id_col="garment_id"):
    """Share of garments spread over several splits, and share of non-train photos whose garment is in train."""
    n_splits = df.groupby(id_col)[split_col].nunique()
    seen = seen_in_train(df, split_col, id_col)
    other = df[split_col] != "train"
    return {
        "garments": len(n_splits),
        "garments_in_several_splits": round(float((n_splits > 1).mean()), 3),
        **{f"{s}_photos_seen_in_train": round(float(seen[df[split_col] == s].mean()), 3)
           for s in sorted(df.loc[other, split_col].unique())},
    }


def grouped_split(df, label_col="label", test_size=0.3, val_size=0.2, seed=42, id_col="garment_id"):
    """Split by garment (both photos always together), stratified on the label.

    Returns one value per photo: 'train', 'val' or 'test'. val_size is a share of the
    garments left after taking out the test set.
    """
    garments = df.groupby(id_col)[label_col].first()   # both photos share the label (99.97%)
    train_ids, test_ids = train_test_split(garments.index, test_size=test_size,
                                           stratify=garments, random_state=seed)
    train_ids, val_ids = train_test_split(train_ids, test_size=val_size,
                                          stratify=garments[train_ids], random_state=seed)
    split = pd.Series("train", index=garments.index)
    split[val_ids] = "val"
    split[test_ids] = "test"
    return df[id_col].map(split)
