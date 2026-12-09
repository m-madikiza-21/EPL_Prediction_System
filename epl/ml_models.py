"""Approach B: calibrated binary classifiers + ensembles on the leakage-free `f_` features.

Sample sizes here are small (hundreds of matches), so every model is heavily regularised and the
default feature set is a compact 'core' subset instead of all ~140 columns.
"""
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from epl.features import feature_columns

ALL_MODELS = ["lr", "rf", "xgb", "lgbm", "vote", "stack"]
MIN_CLASS_COUNT = 8


def core_feature_columns(df: pd.DataFrame, wide: bool = False) -> list[str]:
    cols = feature_columns(df)
    if wide:
        return cols
    keep = [c for c in cols if c.endswith("_r5") or c.endswith("h1share_r10")
            or c.startswith(("f_elo_", "f_rest_"))
            or c in ("f_home_rest_days", "f_away_rest_days", "f_home_rest_avg3", "f_away_rest_avg3")
            or c in ("f_temp_c", "f_humidity_pct", "f_precip_mm", "f_wind_kmh")]
    return sorted(set(keep))


def _pipe(clf, scale: bool = False) -> Pipeline:
    steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return Pipeline(steps + [("clf", clf)])


def _base_estimators(seed: int) -> dict:
    return {
        "lr": _pipe(LogisticRegression(C=0.05, max_iter=2000), scale=True),
        "rf": _pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=15, max_features="sqrt",
                                           n_jobs=-1, random_state=seed)),
        "xgb": _pipe(XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.6, reg_lambda=5.0, min_child_weight=5,
                                   eval_metric="logloss", random_state=seed, n_jobs=1, verbosity=0)),
        "lgbm": _pipe(LGBMClassifier(n_estimators=150, num_leaves=4, learning_rate=0.05, min_child_samples=25,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                                     random_state=seed, verbose=-1, n_jobs=1)),
    }


def fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, models=None, seed: int = 7) -> dict:
    """Train on (Xtr, ytr), return {model_name: P(y=1) for each row of Xte}."""
    models = list(models or ALL_MODELS)
    ytr = np.asarray(ytr, float)
    pos = int(ytr.sum())
    if pos < MIN_CLASS_COUNT or len(ytr) - pos < MIN_CLASS_COUNT:
        return {m: np.full(len(Xte), ytr.mean()) for m in models}   # too little signal: base rate

    base = _base_estimators(seed)
    out: dict[str, np.ndarray] = {}
    need = set(models) | ({"lr", "rf", "xgb", "lgbm"} if "vote" in models else set())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("lr", "rf", "xgb", "lgbm"):
            if name not in need:
                continue
            est = base[name]
            if name != "lr":                       # LR is already well-calibrated; trees get Platt scaling
                est = CalibratedClassifierCV(est, method="sigmoid", cv=3)
            out[name] = est.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        if "vote" in models:
            out["vote"] = np.mean([out[k] for k in ("lr", "rf", "xgb", "lgbm")], axis=0)
        if "stack" in models:
            st = StackingClassifier(estimators=list(_base_estimators(seed).items()),
                                    final_estimator=LogisticRegression(C=1.0), cv=3,
                                    stack_method="predict_proba")
            out["stack"] = st.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return {m: np.clip(out[m], 1e-4, 1 - 1e-4) for m in models}
