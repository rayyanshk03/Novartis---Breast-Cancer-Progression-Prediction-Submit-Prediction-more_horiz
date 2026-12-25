"""Round 2: tuning around the compact set, plus out-of-fold score on trial-like registry patients."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from data import load
from experiment import transfer_splits
from features import CORE, TRIAL as SAFE, build
from metric import cindex
from models import PriorCox, XGBCox, extra_trees, kernel, rank01
from priors import PRIOR

d, T = load("data", "train"); X = build(d, T); t = d.PROGRESSDAY.to_numpy(); e = d.PROGRESS.to_numpy()
SMALL = ["age", "grade", "n_sites", "METALOC4", "RECSTATUS2", "tfi_decay", "med_progressed", "med_advanced", "ecog_any", "THERAPY1"]
S = {f"cox core lam{l}": (CORE, lambda l=l: PriorCox(l, PRIOR)) for l in (.03, .1, .3, 1.)}
S |= {f"cox safe lam{l}": (SAFE, lambda l=l: PriorCox(l, PRIOR)) for l in (.1, .3, 1.)}
S |= {"cox small": (SMALL, lambda: PriorCox(.1, PRIOR)),
      "xgb d2": (CORE, lambda: XGBCox(seeds=3, rounds=250, max_depth=2)), "xgb d3": (CORE, lambda: XGBCox(seeds=3, rounds=150)),
      "xgb safe d2": (SAFE, lambda: XGBCox(seeds=3, rounds=250, max_depth=2)),
      "svr .01": (CORE, kernel), "svr .003": (CORE, lambda: kernel(.003, 1.)), "svr safe": (SAFE, lambda: kernel(.003, 1.)),
      "trees": (CORE, extra_trees), "trees safe": (SAFE, extra_trees)}
B = {"B4 core": ["cox core lam0.1", "xgb d2", "svr .01", "trees"], "B3 core": ["cox core lam0.1", "xgb d2", "svr .01"],
     "B2 cox+xgb": ["cox core lam0.1", "xgb d2"], "B4 safe": ["cox safe lam0.1", "xgb safe d2", "svr safe", "trees safe"],
     "B2 safe": ["cox safe lam0.1", "svr safe"]}
like = ((X.age <= 2) & ~(X.ECOG_ECOG_base >= 2) & (X.med_advanced == 0)).to_numpy()


def score(tr, va):
    p = {k: rank01(mk().fit(X[c].iloc[tr], t[tr], e[tr]).predict(X[c].iloc[va])) for k, (c, mk) in S.items()}
    return p | {b: np.mean([p[k] for k in ks], 0) for b, ks in B.items()}


rows, lk = [], []
for r in range(6):
    oof = {}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=200 + r).split(X, e):
        p = score(tr, va); rows.append({k: cindex(t[va], e[va], q) for k, q in p.items()})
        for k, q in p.items(): oof.setdefault(k, np.zeros(len(X)))[va] = q
    lk.append({k: cindex(t[like], e[like], q[like]) for k, q in oof.items()})
cv, lk = pd.DataFrame(rows), pd.DataFrame(lk)
tf = pd.DataFrame({k: {m: cindex(t[va], e[va], q) for m, q in score(tr, va).items()} for k, (tr, va) in transfer_splits(X).items()})
dd = cv.sub(cv["cox core lam0.1"], axis=0)
print("trial-like patients", like.sum(), "events", e[like].sum())
print(pd.DataFrame({"cv": cv.mean(), "vs_cox": dd.mean(), "won": (dd > 0).mean(), "trial_like": lk.mean(), "transfer": tf.mean(axis=1),
                    "old>young": tf["old>young"]}).round(4).to_string())
te, tt = load("data", "test"); Z = build(te, tt)
print("\nfilled in / 3 placeholder trial rows:"); print(Z[(te.STUDYTYPE == 1).to_numpy()][CORE].notna().sum().to_dict())
