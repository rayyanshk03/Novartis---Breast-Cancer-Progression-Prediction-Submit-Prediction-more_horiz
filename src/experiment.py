"""Paired comparison of candidate models: repeated CV plus transfer tests between patient groups."""
import argparse
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from data import load
from features import CLINICAL, CORE, build, full_columns
from metric import cindex
from models import PriorCox, XGBCox, extra_trees, kernel, rank01
from priors import PRIOR


def candidates(X):
    full = full_columns(X); mid = [c for c in full if not c.startswith(("SAE", "CTCSOC", "CTCHLG", "MHSOC", "CMATC"))]
    return {
        "old clinical": (CLINICAL, lambda: PriorCox(.1, PRIOR)),
        "core ridge": (CORE, lambda: PriorCox(.1)),
        "core prior": (CORE, lambda: PriorCox(.1, PRIOR)),
        "mid ridge": (mid, lambda: PriorCox(.5)),
        "full ridge": (full, lambda: PriorCox(1.)),
        "xgb core": (CORE, lambda: XGBCox(seeds=2, rounds=150)),
        "xgb mid": (mid, lambda: XGBCox(seeds=2, rounds=150)),
        "trees core": (CORE, extra_trees),
        "trees mid": (mid, extra_trees),
        "svr core": (CORE, kernel),
    }


BLENDS = {
    "B core+trees": ["core prior", "trees core", "xgb core"],
    "B wide": ["core prior", "mid ridge", "trees mid", "xgb mid"],
    "B all": ["core prior", "mid ridge", "full ridge", "xgb mid", "trees core", "trees mid", "svr core"],
}


def transfer_splits(X):
    """Train on group A, score the rest: stand-ins for registry-to-trial shift."""
    v = X["proto_VS_n"] + X["proto_ECOG_n"] + X["proto_QS1_n"]
    g = {"old>young": X.age >= 4, "young>old": X.age <= 3, "sparse>dense": v <= v.median(),
         "dense>sparse": v > v.median(), "NSAI>rest": X.THERAPY2 == 1,
         "pretreated>naive": X.med_n > 0, "naive>pretreated": X.med_n == 0}
    return {k: (np.flatnonzero(m), np.flatnonzero(~m)) for k, m in g.items()}


def run(X, t, e, S, blends, repeats):
    def score(tr, va):
        p = {k: rank01(mk().fit(X[c].iloc[tr], t[tr], e[tr]).predict(X[c].iloc[va])) for k, (c, mk) in S.items()}
        p |= {b: np.mean([p[k] for k in ks], 0) for b, ks in blends.items()}
        return {k: cindex(t[va], e[va], q) for k, q in p.items()}
    cv = pd.DataFrame([score(tr, va) for r in range(repeats)
                       for tr, va in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(X, e)])
    tf = pd.DataFrame({k: score(*s) for k, s in transfer_splits(X).items()})
    return cv, tf


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data", default="data"); a.add_argument("--repeats", type=int, default=4)
    a = a.parse_args(); d, T = load(a.data, "train"); X = build(d, T)
    cv, tf = run(X, d.PROGRESSDAY.to_numpy(), d.PROGRESS.to_numpy(), candidates(X), BLENDS, a.repeats)
    diff = cv.sub(cv["old clinical"], axis=0)
    out = pd.DataFrame({"cv": cv.mean(), "gain": diff.mean(), "folds_won": (diff > 0).mean(), "transfer": tf.mean(axis=1), "worst": tf.min(axis=1)})
    print(out.round(4).to_string()); print(); print(tf.round(3).to_string())
