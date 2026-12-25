"""Repeated CV on the registry, plus a rough stand-in for the trial half.

Trial proxy: train on patients a trial would likely have refused (ECOG >= 2 or earlier
drugs for advanced disease), score the rest. It is small and only rules models out.
Prints aggregates only.
"""
import argparse
import numpy as np
from sklearn.model_selection import StratifiedKFold
from data import load
from features import CLINICAL, build, full_columns
from metric import cindex
from models import PriorCox, XGBCox, rank01
from priors import PRIOR


def specs(X):
    full = full_columns(X)
    return {
        "clinical ridge": (CLINICAL, lambda: PriorCox(0.1)),
        "clinical + prior": (CLINICAL, lambda: PriorCox(0.1, PRIOR)),
        "full ridge": (full, lambda: PriorCox(1.0)),
        "xgb cox full": (full, lambda: XGBCox(seeds=2)),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--repeats", type=int, default=5)
    a = a.parse_args()
    df, tabs = load(a.data, "train")
    X = build(df, tabs)
    t, e = df["PROGRESSDAY"].to_numpy(float), df["PROGRESS"].to_numpy()
    S = specs(X)
    res = {k: [] for k in [*S, "blend"]}
    for rep in range(a.repeats):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, e):
            ps = []
            for k, (cols, mk) in S.items():
                p = mk().fit(X[cols].iloc[tr], t[tr], e[tr]).predict(X[cols].iloc[va])
                res[k].append(cindex(t[va], e[va], p)); ps.append(rank01(p))
            res["blend"].append(cindex(t[va], e[va], np.mean(ps, axis=0)))
    refused = ((X["ECOG_ECOG_base"] >= 2) | (X["med_advanced"] == 1)).to_numpy()
    print(f"patients {len(X)}  events {int(e.sum())}  trial-refused {int(refused.sum())}")
    for k, v in res.items():
        line = f"{k:18s} CV {np.mean(v):.4f}  fold sd {np.std(v):.4f}"
        if k in S and refused.sum() >= 50:
            cols, mk = S[k]
            p = mk().fit(X[cols][refused], t[refused], e[refused]).predict(X[cols][~refused])
            line += f"  trial proxy {cindex(t[~refused], e[~refused], p):.4f}"
        print(line)


if __name__ == "__main__":
    main()
