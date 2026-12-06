"""Model definitions and evaluation helpers for RQ2.

Everything that learns from data (scaling, encoding) sits inside a sklearn
Pipeline, so cross-validation fits it on the training folds only (no leakage).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import BILL_AMT, PAY_AMT, PAY_STATUS, SEED

NOMINAL = ["SEX", "EDUCATION", "MARRIAGE"]
MONEY = ["LIMIT_BAL"] + BILL_AMT + PAY_AMT
ORDINAL = ["AGE"] + PAY_STATUS
FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_STATUS + BILL_AMT + PAY_AMT
TARGET = "DEFAULT"


def signed_log1p(x):
    """log(1+|x|) keeping the sign: tames heavy right skew; BILL_AMT can be negative.
    Stateless (learns nothing), so it cannot leak information."""
    return np.sign(x) * np.log1p(np.abs(x))


def build_logreg() -> Pipeline:
    """Baseline: logistic regression with one-hot nominal codes, log-scaled money, standardised numbers."""
    pre = ColumnTransformer([
        ("nominal", OneHotEncoder(drop="first", handle_unknown="ignore"), NOMINAL),
        ("money", Pipeline([("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                            ("scale", StandardScaler())]), MONEY),
        ("ordinal", StandardScaler(), ORDINAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def build_xgb(**params) -> XGBClassifier:
    """Gradient-boosted trees on the 23 raw features (trees need no scaling or encoding)."""
    base = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=1, tree_method="hist",
                eval_metric="logloss", random_state=SEED, n_jobs=-1)
    base.update(params)
    return XGBClassifier(**base)


def metrics(y, p) -> dict:
    return {"roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "ece": ece(y, p)}


def ece(y, p, n_bins=10) -> float:
    """Expected Calibration Error with equal-count (quantile) bins:
    weighted mean |observed default rate - mean predicted probability| across bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = pd.qcut(p, q=n_bins, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b", observed=True)
    g = d.agg(obs=("y", "mean"), pred=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["obs"] - g["pred"]).abs()).sum() / g["n"].sum())


def reliability_table(y, p, n_bins=10) -> pd.DataFrame:
    """Per-bin mean predicted probability vs observed default rate (for the reliability diagram)."""
    from src.viz import wilson_ci
    bins = pd.qcut(np.asarray(p), q=n_bins, duplicates="drop")
    g = (pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "b": bins})
         .groupby("b", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"), k=("y", "sum"))
         .reset_index(drop=True))
    g["lo"], g["hi"] = wilson_ci(g["k"], g["n"])
    return g


def bootstrap_diff(y, p_a, p_b, metric_fn, n_boot=1000, seed=SEED):
    """Paired bootstrap on the test set: CI of metric(b) - metric(a) using the same resampled rows."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = metric_fn(y[idx], p_b[idx]) - metric_fn(y[idx], p_a[idx])
    return diffs
