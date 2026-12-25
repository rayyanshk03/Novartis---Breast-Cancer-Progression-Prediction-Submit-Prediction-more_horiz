"""Does relearning the ranking on the target patients help? Fresh folds and fresh shifted groups.

Shifted groups: a random direction through the patients' columns splits them in half; train on one
half, rank the other. In the `hidden` runs a random third of the coded count columns is taken away
from training, like the columns that only vary in the trial, and given back for relearning.
"""
import warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from adapt import relearn
from data import load
from features import TRIAL, build
from metric import cindex
from models import PriorCox, rank01
from priors import PRIOR
from wide import COUNTS, WidePanel, build_wide, usable
warnings.filterwarnings("ignore")
d, T = load("data", "train"); X = build(d, T)[TRIAL]; W = build_wide(d, T)
t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(); rng = np.random.default_rng(2026)


def score(a, b, hide=()):
    seen = W.drop(columns=list(hide))
    p = rank01(WidePanel(1).fit(seen.iloc[a], t[a], e[a]).predict(seen.iloc[b]))
    now = rank01(.65 * p + .35 * rank01(PriorCox(1.0, PRIOR).fit(X.iloc[a], t[a], e[a]).predict(X.iloc[b])))
    c = lambda v: cindex(t[b], e[b], v); base = c(now); out = {"now": base}
    for lam in (.1, .3, 1.):
        q = rank01(relearn(W.iloc[b], now, lam))
        out |= {f"lam {lam} share {s}": c((1 - s) * now + s * q) - base for s in (.3, .6)}
    if len(hide):
        q = rank01(relearn(seen.iloc[b], now)); out["lam 0.3 share 0.3, hidden columns left out"] = c(.7 * now + .3 * q) - base
    return out


def show(name, rows):
    R = pd.DataFrame(rows); print(f"\n{name}: {len(R)} splits, now {R.pop('now').mean():.4f}")
    print(pd.DataFrame({"gain": R.mean(), "sd of splits": R.std(), "wins": (R > 0).mean()}).round(4).to_string())


if __name__ == "__main__":
    show("fresh folds", [score(a, b) for r in range(4) for a, b in StratifiedKFold(5, shuffle=True, random_state=3100 + r).split(W, e)])
    core = [c for c in usable(W) if not c.startswith(COUNTS)]; Z = W[core].rank().fillna(len(W) / 2); Z = ((Z - Z.mean()) / Z.std()).to_numpy()
    halves = []
    for _ in range(20):
        v = Z @ rng.normal(size=Z.shape[1]); o = np.argsort(v); halves.append((np.sort(o[:573]), np.sort(o[573:])))
    show("fresh shifted halves", [score(a, b) for a, b in halves])
    codes = [c for c in usable(W) if c.startswith(COUNTS)]
    show("shifted halves, a third of coded columns hidden", [score(a, b, rng.choice(codes, len(codes) // 3, replace=False)) for a, b in halves])
