"""Cleaning of the second-hand clothing metadata (from notebook ap_inputml).

Turns one Hugging Face split (train or test) into one clean row per garment,
with the Reuse / Recycle target and the engineered features used by the models.
"""
import re

import pandas as pd

# Usage text -> target. Export and other labels are dropped.
LABEL_MAP = {"reuse": "Reuse", "recycle": "Recycle", "rcycle": "Recycle"}

# Fibre name variants (English, Swedish, abbreviations). Order matters:
# an abbreviation like "poly" goes to the first fibre that fits (polyester).
FIBRES = {
    "cotton": ["cotton", "bomull"],
    "polyester": ["polyester"],
    "polyamide": ["polyamide", "polyamid", "nylon"],
    "elastane": ["elastane", "elastan", "spandex", "lycra"],
    "viscose": ["viscose", "viskos", "rayon"],
    "wool": ["wool", "ull", "merino"],
    "acrylic": ["acrylic", "akryl"],
    "linen": ["linen", "lin"],
    "silk": ["silk", "siden"],
    "lyocell_modal": ["lyocell", "tencel", "modal"],
}
SYNTHETIC = ["polyester", "polyamide", "elastane", "acrylic"]

# Fibre columns kept for the models (linen and lyocell_modal are too rare)
FIBRE_COLS = ["cotton_%", "polyester_%", "polyamide_%", "elastane_%",
              "viscose_%", "wool_%", "acrylic_%", "silk_%"]

DAMAGE_COLS = ["damage", "damage2", "damage3"]

# Matches "95% cotton" as well as "cotton 95%"
PAIR = re.compile(r"(\d+(?:[.,]\d+)?)\s*%\s*([a-zà-ÿ]+)|([a-zà-ÿ]+)\s*(\d+(?:[.,]\d+)?)\s*%")


def match_fibre(word):
    """Return the fibre a word refers to (full name, longer word or abbreviation), or None."""
    for fibre, names in FIBRES.items():
        for name in names:
            if word.startswith(name) or (len(word) >= 3 and name.startswith(word)):
                return fibre
    return None


def parse_material(text):
    """Turn a material text like '95% cotton, 5% elastane' into {fibre: percentage}."""
    out = {f: 0.0 for f in FIBRES}
    for m in PAIR.finditer(str(text).lower()):
        pct = float((m.group(1) or m.group(4)).replace(",", "."))
        fibre = match_fibre(m.group(2) or m.group(3))
        if fibre:
            out[fibre] += pct
    return out


def prepare(split, fibre_cols=FIBRE_COLS):
    """Apply every cleaning step to one split (train or test) and return a DataFrame."""
    # 1. Table without images, label numbers -> names
    d = split.remove_columns("image").to_pandas()
    for col, feat in split.features.items():
        if hasattr(feat, "int2str") and col in d.columns:
            d[col] = d[col].map(lambda i, f=feat: f.int2str(int(i)) if pd.notna(i) and i >= 0 else None)

    # 2. One row per garment (front photo); target = Reuse / Recycle
    d = d[d["image_type"].astype(str).str.strip().str.lower() == "front"].drop_duplicates("filename")
    d["target"] = d["usage"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    d = d[d["target"].notna()]

    # 3. Material -> fibre %; drop garments whose material can't be read
    mat = pd.DataFrame([parse_material(t) for t in d["material"]], index=d.index).add_suffix("_%")
    d = d.join(mat)
    d["n_fibres"] = (mat > 0).sum(axis=1)
    d["main_fibre"] = mat.idxmax(axis=1).str.replace("_%", "").where(mat.max(axis=1) > 0, "unknown")
    d = d[d["n_fibres"] > 0]

    # 4. Impossible fibre totals (>100%) -> rescaled to 100%
    all_fibres = list(mat.columns)
    total = d[all_fibres].sum(axis=1)
    too_high = total > 100
    d.loc[too_high, all_fibres] = d.loc[too_high, all_fibres].div(total[too_high], axis=0) * 100
    d["synthetic_%"] = d[[f"{f}_%" for f in SYNTHETIC]].sum(axis=1)

    # 5. Keep only the chosen fibre columns
    d = d.drop(columns=[c for c in all_fibres if c not in fibre_cols])

    # 6. Damages -> number of damages noted (0-3)
    dmg = d[DAMAGE_COLS].astype(str).apply(lambda s: s.str.strip().str.lower())
    d["n_damages"] = (~dmg.isin(["", "none", "nan"])).sum(axis=1)

    # 7. Holes / smell -> noted yes (1) / no (0)
    for col in ["holes", "smell"]:
        d[f"has_{col}"] = d[col].astype(str).str.strip().str.lower().isin(["minor", "major"]).astype(int)

    # 8. Stains -> No / Minor / Major / Not recorded ("Yes" counted as Minor)
    s = d["stains"].astype(str).str.strip().str.lower()
    d["stains_clean"] = s.map({"no": "No", "minor": "Minor", "yes": "Minor", "major": "Major"}).fillna("Not recorded")

    # 9. Trend -> Vintage / Denim / Other / Not recorded
    s = d["trend"].astype(str).str.strip().str.lower()
    d["trend_group"] = "Not recorded"
    d.loc[s.isin(["70s", "80s", "90s"]), "trend_group"] = "Vintage"
    d.loc[s == "denim", "trend_group"] = "Denim"
    d.loc[s.isin(["sports", "leather", "no trend"]), "trend_group"] = "Other"

    # 10. Pattern / season: empty -> "Not recorded"
    for col in ["pattern", "season"]:
        s = d[col].astype(str).str.strip()
        d[col] = s.where(~s.str.lower().isin(["", "nan", "none"]), "Not recorded").str.capitalize()

    # 11. True/False -> 1/0
    d[["brand_missing", "styleholes"]] = d[["brand_missing", "styleholes"]].astype(int)

    return d
