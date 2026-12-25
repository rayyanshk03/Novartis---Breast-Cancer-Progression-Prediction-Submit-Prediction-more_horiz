"""Wide panel against the submitted trial recipe. Local tests cannot see the trial half; they catch bugs."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from data import load
from experiment import transfer_splits
from features import TRIAL, build
from metric import cindex
from models import PriorCox, rank01
from priors import PRIOR
from wide import WidePanel, build_wide, usable

d, T = load("data", "train"); X = build(d, T); W = build_wide(d, T)
t, e = d.PROGRESSDAY.to_numpy(), d.PROGRESS.to_numpy()
like = ((X.age <= 2) & ~(X.ECOG_ECOG_base >= 2) & (X.med_advanced == 0)).to_numpy()
print("columns", W.shape[1], "usable", len(usable(W)))


def score(tr, va):
    m = WidePanel(2).fit(W.iloc[tr], t[tr], e[tr]).members(W.iloc[va])
    p = {"submitted": rank01(PriorCox(1., PRIOR).fit(X[TRIAL].iloc[tr], t[tr], e[tr]).predict(X[TRIAL].iloc[va]))}
    p |= dict(zip(["ridge", "boost all", "trees", "boost clinical"], m.T)) | {"WIDE": m.mean(1)}
    return p | {"half and half": rank01(p["WIDE"]) + p["submitted"]}


rows, lk, rho = [], [], []
for r in range(4):
    o = {}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=300 + r).split(X, e):
        p = score(tr, va); rows.append({k: cindex(t[va], e[va], q) for k, q in p.items()})
        rho.append(np.corrcoef(rank01(p["WIDE"]), p["submitted"])[0, 1])
        for k, q in p.items(): o.setdefault(k, np.zeros(len(X)))[va] = q
    lk.append({k: cindex(t[like], e[like], q[like]) for k, q in o.items()})
cv = pd.DataFrame(rows)
tf = pd.DataFrame({k: {m: cindex(t[b], e[b], q) for m, q in score(a, b).items()} for k, (a, b) in transfer_splits(X).items()})
print(pd.DataFrame({"cv": cv.mean(), "wins_vs_submitted": cv.gt(cv["submitted"], axis=0).mean(), "trial_like": pd.DataFrame(lk).mean(),
                    "transfer": tf.mean(axis=1), "worst": tf.min(axis=1)}).round(4).to_string())
print("rank correlation with submitted recipe %.2f" % np.mean(rho))
