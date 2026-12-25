"""Fresh-seed check of the two submitted recipes against simpler versions."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from data import load
from experiment import transfer_splits
from features import CORE, TRIAL, build
from metric import cindex
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR

d, T = load("data", "train"); X = build(d, T); t = d.PROGRESSDAY.to_numpy(); e = d.PROGRESS.to_numpy()
OLD = {k: PRIOR[k] for k in ("age", "n_sites", "med_advanced")}
S = {"cox": (CORE, lambda: PriorCox(.3, PRIOR)), "xgb": (CORE, lambda: XGBCox(seeds=3, rounds=250, max_depth=2)), "svr": (CORE, kernel)}
S |= {f"trial {n} lam{l}": (TRIAL, lambda l=l, p=p: PriorCox(l, p)) for l in (.3, 1., 3.) for n, p in (("zero", {}), ("3 priors", OLD), ("6 priors", PRIOR))}
like = ((X.age <= 2) & ~(X.ECOG_ECOG_base >= 2) & (X.med_advanced == 0)).to_numpy()


def score(tr, va):
    p = {k: rank01(m().fit(X[c].iloc[tr], t[tr], e[tr]).predict(X[c].iloc[va])) for k, (c, m) in S.items()}
    return p | {"REGISTRY BLEND": (p["cox"] + p["xgb"] + p["svr"]) / 3}


rows, lk = [], []
for r in range(10):
    o = {}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=900 + r).split(X, e):
        p = score(tr, va); rows.append({k: cindex(t[va], e[va], q) for k, q in p.items()})
        for k, q in p.items(): o.setdefault(k, np.zeros(len(X)))[va] = q
    lk.append({k: cindex(t[like], e[like], q[like]) for k, q in o.items()})
tf = pd.DataFrame({k: {m: cindex(t[va], e[va], q) for m, q in score(tr, va).items()} for k, (tr, va) in transfer_splits(X).items()})
cv = pd.DataFrame(rows)
print(pd.DataFrame({"cv": cv.mean(), "fold_sd": cv.std(), "trial_like": pd.DataFrame(lk).mean(), "transfer": tf.mean(axis=1), "worst": tf.min(axis=1)}).round(4).to_string())
