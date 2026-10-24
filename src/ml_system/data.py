"""The single owner of UCI Adult source-data parsing and feature schema."""

from __future__ import annotations

import pandas as pd

ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
NUMERIC_FEATURES = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL_FEATURES = [
    "workclass", "education", "marital_status", "occupation", "relationship", "native_country",
]
FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
INCOME_LABELS = {"<=50K": 0, ">50K": 1}


def clean_adult_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize UCI fields, reject unknown targets, and remove incomplete rows."""
    missing = set(ADULT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing Adult columns: {sorted(missing)}")
    cleaned = frame.loc[:, ADULT_COLUMNS].copy()
    for column in cleaned.select_dtypes(include="object"):
        cleaned[column] = cleaned[column].astype(str).str.strip()
    cleaned["income"] = cleaned["income"].str.rstrip(".")
    labels = set(cleaned["income"].dropna().unique())
    unexpected = labels - set(INCOME_LABELS)
    if unexpected:
        raise ValueError(f"Unexpected income labels: {sorted(unexpected)}")
    cleaned["income"] = cleaned["income"].map(INCOME_LABELS)
    cleaned = cleaned.replace("?", pd.NA).dropna(subset=[*FEATURE_COLUMNS, "income"])
    return cleaned.reset_index(drop=True)


def load_adult_data(url: str = ADULT_URL) -> pd.DataFrame:
    """Download and clean the official UCI Adult training dataset."""
    raw = pd.read_csv(url, names=ADULT_COLUMNS, skipinitialspace=True, na_values="?", header=None)
    return clean_adult_data(raw)
