"""Univariate Cox z-scores for every feature. Aggregates only."""
import sys
import numpy as np, pandas as pd
from data import load
from features import build


def uni_z(X, t, e):
    """Score-test z for each column (missing = median)."""
    o = np.argsort(-t, kind="stable"); t, e = t[o], e[o].astype(float)
    end = np.searchsorted(-t, -t, side="right")
    Z = X.fillna(X.median()).to_numpy()[o]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    n = end[:, None]
    m = np.cumsum(Z, 0)[end - 1] / n; v = np.cumsum(Z**2, 0)[end - 1] / n - m**2
    return pd.Series((e[:, None] * (Z - m)).sum(0) / np.sqrt((e[:, None] * v).sum(0) + 1e-12), X.columns)


if __name__ == "__main__":
    d, T = load(sys.argv[1] if len(sys.argv) > 1 else "data", "train")
    X = build(d, T); X = X[[c for c in X if (X[c].fillna(0) != 0).sum() >= 15 and X[c].nunique() > 1]]
    z = uni_z(X, d.PROGRESSDAY.to_numpy(), d.PROGRESS.to_numpy())
    s = pd.DataFrame({"z": z.round(2), "nonzero": (X.fillna(0) != 0).sum(), "missing": X.isna().sum()})
    print(len(z), "features;", (z.abs() > 1.96).sum(), "with |z|>1.96, about", round(len(z) * .05), "expected by chance")
    print(s.reindex(z.abs().sort_values(ascending=False).index).head(60).to_string())
