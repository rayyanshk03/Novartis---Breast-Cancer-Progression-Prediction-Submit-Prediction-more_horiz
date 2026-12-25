"""Registry half: compact blend, wide panel, and mixes of the two, on the same fresh folds."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from data import load
from experiment import transfer_splits
from features import CORE, build
from metric import cindex
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR
from wide import WidePanel, build_wide

d, T = load("data", "train"); X = build(d, T); W = build_wide(d, T)
t, e = d.PROGRESSDAY.to_numpy(), d.PROGRESS.to_numpy()


def score(tr, va):
    ms = (PriorCox(.3, PRIOR), XGBCox(seeds=3, rounds=250, max_depth=2), kernel())
    c = rank01(np.mean([rank01(m.fit(X[CORE].iloc[tr], t[tr], e[tr]).predict(X[CORE].iloc[va])) for m in ms], axis=0))
    w = rank01(WidePanel(2).fit(W.iloc[tr], t[tr], e[tr]).predict(W.iloc[va]))
    return {"compact (submitted)": c} | {f"wide share {s:.2f}": (1 - s) * c + s * w for s in (.25, .5, .75, 1.)}


rows = [{k: cindex(t[va], e[va], q) for k, q in score(tr, va).items()} for r in range(6)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=500 + r).split(X, e)]
cv = pd.DataFrame(rows); ref = cv["compact (submitted)"]
tf = pd.DataFrame({k: {m: cindex(t[b], e[b], q) for m, q in score(a, b).items()} for k, (a, b) in transfer_splits(X).items()})
print(pd.DataFrame({"cv": cv.mean(), "gain": cv.sub(ref, axis=0).mean(), "folds_won": cv.gt(ref, axis=0).mean(),
                    "transfer": tf.mean(axis=1), "worst": tf.min(axis=1)}).round(4).to_string())
