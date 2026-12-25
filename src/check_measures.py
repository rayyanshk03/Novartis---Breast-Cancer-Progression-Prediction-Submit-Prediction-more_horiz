"""Which repeated measurements should the wide panel keep? Fresh folds, both recipes, same patients for all.

`shrunk` = straight-line summaries from curves.shrink. Heart tests and blood pressure are the noisy ones;
ECOG, quality-of-life scores and weight have a published link with progression.
"""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from curves import CURVE_COLUMNS as ALL, shrink
from data import load
from features import CORE, build
from metric import cindex
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR
from transfer import View, halves, panel

CLIN = ("ECOG_", "SCORE", "WEIGHT_", "BMI_")
seed, reps = int(sys.argv[1]), int(sys.argv[2]); d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy()
v = View(d, T); C = build(d, T)[CORE].reset_index(drop=True); curve = [c for c in ALL if c in v.W]; W0 = v.W.drop(columns=curve)


def scores(a, b, full=True):
    S = {k: s[a] for k, s in v.S.items()}; E = pd.concat([shrink(S, S).set_index(v.W.index[a]), shrink(S, {k: s[b] for k, s in v.S.items()}).set_index(v.W.index[b])])
    V = {"now": v.W, "shrunk all": W0.join(E), "shrunk clinical only": W0.join(E[[c for c in E if c.startswith(CLIN)]]),
         "raw clinical only": W0.join(v.W[[c for c in curve if c.startswith(CLIN)]]), "none": W0}
    comp = rank01(PriorCox(1., PRIOR).fit(v.X.iloc[a], t[a], e[a]).predict(v.X.iloc[b])); out = {}
    small = rank01(np.mean([rank01(m.fit(C.iloc[a], t[a], e[a]).predict(C.iloc[b])) for m in (PriorCox(.3, PRIOR), XGBCox(3, 250, max_depth=2), kernel())], axis=0))
    out["R compact alone"] = small
    for k, F in V.items():
        p = rank01(np.mean([rank01(m.predict(F.loc[v.W.index[b], c])) for c, m in panel(F.loc[v.W.index[a]], t[a], e[a])], axis=0))
        out[f"R {k}"] = .5 * p + .5 * small; out[f"T {k}"] = .65 * p + .35 * comp; out[f"P {k}"] = p
    return out


F, H, oof = [], [], []
for r in range(reps):
    o = {}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e):
        p = scores(a, b); F.append({k: cindex(t[b], e[b], q) for k, q in p.items()})
        for k, q in p.items(): o.setdefault(k, np.zeros(len(t)))[b] = rank01(q)
    oof.append(o)
for a, b in halves(v.W, 4 * reps, seed): H.append({k: cindex(t[b], e[b], q) for k, q in scores(a, b).items()})
F, H = pd.DataFrame(F), pd.DataFrame(H); base = lambda k: k[:2] + "now"
g = np.random.default_rng(seed); boot = {k: [] for k in F}
for _ in range(300):
    i = g.integers(0, len(t), len(t)); s = {k: np.mean([cindex(t[i], e[i], o[k][i]) for o in oof]) for k in F}
    for k in F: boot[k].append(s[k] - s[base(k)])
print(pd.DataFrame({k: {"folds": F[k].mean(), "gain": (F[k] - F[base(k)]).mean(), "wins": (F[k] > F[base(k)]).mean(), "low": np.quantile(boot[k], .025), "high": np.quantile(boot[k], .975),
                        "halves gain": (H[k] - H[base(k)]).mean(), "halves wins": (H[k] > H[base(k)]).mean()} for k in F}).T.round(4).sort_index().to_string())
