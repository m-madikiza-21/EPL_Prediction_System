"""Evaluation: Brier, log-loss, ROC-AUC, normalised MCC, calibration error, walk-forward blocks."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, matthews_corrcoef, roc_auc_score


def iter_blocks(dates: pd.Series, min_train: int = 250, block_days: int = 28):
    """Yield (t0, train_index, test_index). Train = every match strictly BEFORE t0; test = matches
    in [t0, t0 + block_days). `dates` must be sorted ascending."""
    dates = pd.to_datetime(dates)
    t0 = dates.iloc[min_train]
    last = dates.max()
    while t0 <= last:
        te = dates.index[(dates >= t0) & (dates < t0 + pd.Timedelta(days=block_days))]
        tr = dates.index[dates < t0]
        if len(te):
            yield t0, tr, te
        t0 += pd.Timedelta(days=block_days)


def calibration_table(y, p, bins: int = 8) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    return df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).reset_index()


def ece(y, p, bins: int = 8) -> float:
    t = calibration_table(y, p, bins)
    return float((t["n"] * (t["mean_pred"] - t["observed"]).abs()).sum() / t["n"].sum())


def metrics(y, p, base_rate: float | None = None) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    base = float(y.mean()) if base_rate is None else base_rate
    brier = float(np.mean((p - y) ** 2))
    brier_base = float(np.mean((base - y) ** 2))
    two_classes = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "brier": brier,
        "brier_skill": 1 - brier / brier_base if brier_base > 0 else np.nan,   # >0 beats base rate
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if two_classes else np.nan,
        # Normalised MCC in [0, 1]: (MCC + 1) / 2 at a 0.5 threshold (0.5 = no skill)
        "nmcc": float((matthews_corrcoef(y, p >= 0.5) + 1) / 2) if two_classes else np.nan,
        "ece": ece(y, p) if len(y) >= 40 else np.nan,
    }


def summarise(oos: pd.DataFrame) -> pd.DataFrame:
    """oos columns: match_id, model, target, p, y  ->  one metrics row per (target, model)."""
    rows = []
    for (tgt, model), g in oos.groupby(["target", "model"]):
        rows.append({"target": tgt, "model": model, **metrics(g["y"], g["p"])})
    return pd.DataFrame(rows).sort_values(["target", "logloss"]).reset_index(drop=True)
