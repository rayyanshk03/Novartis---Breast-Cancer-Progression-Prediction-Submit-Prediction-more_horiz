"""Repeated measurements as one straight line per patient, pulled toward the average patient.

Two visits say little about a trend, so a patient seen twice is pulled further in than one seen nine times.
"""
import numpy as np
import pandas as pd
from wide import MEASURES

CURVE = ("first", "last", "min", "max", "mean", "slope", "base", "late", "change")
CURVE_COLUMNS = [f"{m}_{s}" for m in [*[c for _, cs in MEASURES.values() for c in cs], "BMI"] for s in CURVE]


def curve_stats(main, tabs):
    """Per patient and measurement: the sums that a straight-line model needs (day in units of 30)."""
    out = {}
    for n, (day, cols) in MEASURES.items():
        for c in cols:
            d = tabs[n][["USUBJID", day, c]].dropna(); x, y = d[day] / 30, d[c]
            s = pd.DataFrame({"n": 1., "x": x, "xx": x * x, "y": y, "xy": x * y, "yy": y * y}).groupby(d["USUBJID"]).sum()
            out[c] = s.reindex(main["USUBJID"]).fillna(0).to_numpy(float)
    return out


def _line(S, b, D, s2):
    """Expected intercept and slope of each patient, their uncertainty, and the design sums."""
    n, x, xx, y, xy, _ = S.T; A = np.stack([np.stack([n, x], -1), np.stack([x, xx], -1)], -2)
    V = np.linalg.inv(np.linalg.inv(D) + A / s2)
    return b + np.einsum("nij,nj->ni", V, np.stack([y, xy], -1) / s2 - np.einsum("nij,j->ni", A, b) / s2), V, A


def shrink(train, target, rounds=80):
    """Random intercept and slope fitted by EM on training patients, then each target patient's own line."""
    F = {}
    for c, S in train.items():
        S, T = S[S[:, 0] > 0], target[c]; m = np.full((len(T), 2), np.nan)
        if len(S) >= 30:
            N = S[:, 0].sum(); mu = S[:, 3].sum() / N; v = max(S[:, 5].sum() / N - mu ** 2, 1e-6)
            b, D, s2 = np.array([mu, 0.]), np.diag([v / 2, v / 20]), v / 2
            for _ in range(rounds):
                h, V, A = _line(S, b, D, s2); q = np.stack([S[:, 3], S[:, 4]], -1)
                s2 = max((S[:, 5].sum() - 2 * (q * h).sum() + np.einsum("ni,nij,nj->", h, A, h) + np.einsum("nij,nji->", A, V)) / N, v * 1e-4)
                b = h.mean(0); D = np.einsum("ni,nj->ij", h - b, h - b) / len(h) + V.mean(0) + np.eye(2) * v * 1e-6
            m = _line(T, b, D, s2)[0]; m[T[:, 0] == 0] = np.nan
        F |= {f"{c}_eb_start": m[:, 0], f"{c}_eb_slope": m[:, 1], f"{c}_eb_day84": m[:, 0] + 2.8 * m[:, 1]}
    return pd.DataFrame(F)


def with_curves(kind, W, V, train, target):
    """Wide tables with the measurement summaries kept as they are, shrunk, or left out."""
    if kind == "raw":
        return W, V
    drop = [c for c in CURVE_COLUMNS if c in W]; W, V = W.drop(columns=drop), V.drop(columns=drop)
    if kind == "none":
        return W, V
    S = curve_stats(*train)
    return W.join(shrink(S, S).set_index(W.index)), V.join(shrink(S, curve_stats(*target)).set_index(V.index))
