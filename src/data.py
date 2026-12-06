"""Load and clean the UCI Default of Credit Card Clients dataset.

Used by every notebook so that all analyses start from the same cleaned data.
data/raw/ is never modified; the cleaned table is written to data/processed/.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "default_of_credit_card_clients.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "credit_default_clean.csv"

SEED = 42  # single place for the random seed

# CSV uses generic codes X1..X23, Y. Names follow the UCI documentation.
RENAME = {
    "X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION", "X4": "MARRIAGE", "X5": "AGE",
    "X6": "PAY_0", "X7": "PAY_2", "X8": "PAY_3", "X9": "PAY_4", "X10": "PAY_5", "X11": "PAY_6",
    "X12": "BILL_AMT1", "X13": "BILL_AMT2", "X14": "BILL_AMT3",
    "X15": "BILL_AMT4", "X16": "BILL_AMT5", "X17": "BILL_AMT6",
    "X18": "PAY_AMT1", "X19": "PAY_AMT2", "X20": "PAY_AMT3",
    "X21": "PAY_AMT4", "X22": "PAY_AMT5", "X23": "PAY_AMT6",
    "Y": "DEFAULT",
}

PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]

SEX_LABELS = {1: "Male", 2: "Female"}
EDUCATION_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MARRIAGE_LABELS = {1: "Married", 2: "Single", 3: "Other"}


def load_raw() -> pd.DataFrame:
    """Read the raw CSV and give columns their documented names."""
    return pd.read_csv(RAW_CSV).rename(columns=RENAME)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Merge undocumented category codes into 'Other'.

    EDUCATION: codes 0, 5, 6 are not described by UCI -> 4 (Other).
    MARRIAGE: code 0 is not described -> 3 (Other).
    PAY_* values -2, -1, 0 are kept as-is (all mean 'no delay' in practice).
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def load_clean(save: bool = False) -> pd.DataFrame:
    df = clean(load_raw())
    if save:
        PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_CSV, index=False)
    return df
