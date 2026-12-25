"""Learning curve: what would more patients buy? Compact blend member and wide panel, same held-out folds."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from data import load
from features import TRIAL, build
from metric import cindex
from models import PriorCox, rank01
from priors import PRIOR
from wide import WidePanel, build_wide

d, T = load("data", "train"); X = build(d, T)[TRIAL]; W = build_wide(d, T); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy()
rng = np.random.default_rng(0); rows = []
for r in range(4):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=40 + r).split(X, e):
        a = rng.permutation(a)
        for f in (.25, .5, .75, 1.):
            i = a[:int(f * len(a))]
            p = rank01(WidePanel(1).fit(W.iloc[i], t[i], e[i]).predict(W.iloc[b])); q = rank01(PriorCox(1., PRIOR).fit(X.iloc[i], t[i], e[i]).predict(X.iloc[b]))
            rows.append({"n": len(a[:int(f * 916)]), "wide": cindex(t[b], e[b], p), "mix": cindex(t[b], e[b], .65 * p + .35 * q)})
R = pd.DataFrame(rows).groupby("n").mean(); print(R.round(4))
x = 1 / np.sqrt(R.index.to_numpy())
for c in R:
    k, m = np.polyfit(x, R[c], 1); print(c, {n: round(m + k / np.sqrt(n), 3) for n in (1146, 2000, 4000, 10000)}, "limit", round(m, 3))
