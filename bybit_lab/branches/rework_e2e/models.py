"""Bounded-compute model wrappers for the E2E rework (CPU only, 1 thread)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

LGBM_PARAMS = {
    "objective": "binary",
    "boosting_type": "gbdt",
    "n_estimators": 60,
    "learning_rate": 0.05,
    "max_depth": 2,
    "num_leaves": 4,
    "min_child_samples": 200,
    "reg_lambda": 20.0,
    "reg_alpha": 5.0,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_jobs": 1,
    "device": "cpu",
    "random_state": 42,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}

MODEL_NAMES = ("shallow_lgbm", "logistic", "sgd")
LABEL_B_MODEL = "shallow_lgbm_label_b"


def make_estimator(name: str):
    if name == "shallow_lgbm":
        return lgb.LGBMClassifier(**LGBM_PARAMS)
    if name == "logistic":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=200, solver="lbfgs",
                                       random_state=42)),
        ])
    if name == "sgd":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", SGDClassifier(loss="log_loss", alpha=0.01, max_iter=200,
                                  tol=1e-3, random_state=42)),
        ])
    raise KeyError(f"unknown model: {name}")


def fit_predict_binary(model_name: str, train_X: np.ndarray, train_y_bin: np.ndarray,
                       predict_X: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit binary classifier on train only, return P(y=1) on predict_X."""
    y = np.asarray(train_y_bin, dtype=np.int32)
    Xtr = np.asarray(train_X, dtype=np.float64 if model_name != "shallow_lgbm" else np.float32)
    Xp = np.asarray(predict_X, dtype=np.float64 if model_name != "shallow_lgbm" else np.float32)
    if len(y) == 0:
        return np.full(len(Xp), 0.5, dtype=np.float32), {"fallback": "empty_train"}
    uniq = np.unique(y)
    if len(uniq) < 2:
        p = float(uniq[0]) if len(uniq) == 1 else 0.5
        return np.full(len(Xp), p, dtype=np.float32), {
            "fallback": "single_class", "constant_prob": p,
            "n_train": int(len(y)),
        }
    est = make_estimator(model_name)
    est.fit(Xtr, y)
    proba = est.predict_proba(Xp)
    classes = list(est.classes_)
    idx = classes.index(1)
    p = proba[:, idx].astype(np.float32)
    return p, {
        "model": model_name,
        "n_train": int(len(y)),
        "params": dict(LGBM_PARAMS) if model_name == "shallow_lgbm" else (
            {"C": 0.05} if model_name == "logistic" else {"alpha": 0.01}),
    }
