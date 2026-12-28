"""How much of the final ranking should be relearned on the patients being ranked? Uses ranks saved by check_recency.py, no refitting.

usage: python src/check_share.py SAVED.pkl [MORE.pkl ...]
"""
import pickle, sys, warnings
import numpy as np, pandas as pd
from adapt import relearn
from data import load
from metric import cindex
from models import rank01
from wide import build_wide
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); W = build_wide(d, T); A = {}; rows = []
    for f in sys.argv[1:]:
        A.update(pickle.load(open(f, "rb")))
    for kind, b, p in A.values():
        new = rank01(np.mean([p[k] for k in ("kernels", "time", "cat_cox", "by_day", "hazard")], axis=0))
        v7 = rank01(.65 * p["wide"] + .35 * p["cox_trial"]); v8 = rank01(.5 * rank01(.5 * p["wide_none"] + .5 * p["compact"]) + .5 * new)
        bases = {"trial V7": v7, "trial V9": rank01(.5 * rank01(.5 * v7 + .5 * new) + .5 * p["study"]), "registry V5": rank01(.5 * p["wide"] + .5 * p["compact"]), "registry V9": rank01(.5 * v8 + .5 * p["study"])}
        r = {"kind": kind}
        for n, now in bases.items():
            r[n, "now", 0.] = cindex(t[b], e[b], now)
            for lam in (.1, .3, 1.):
                q = rank01(relearn(W.iloc[b], now, lam))
                for s in (.3, .6, 1.):
                    r[n, f"lam {lam}", s] = cindex(t[b], e[b], (1 - s) * now + s * q) - r[n, "now", 0.]
        rows.append(r)
    R = pd.DataFrame(rows); kind = R.pop("kind"); out = {}
    for k in ("folds", "halves"):
        r = R[kind == k]; out[k] = r.mean(); out[k + " won"] = (r > 0).mean()
    Z = pd.DataFrame(out).round(4); Z.index = pd.MultiIndex.from_tuples(Z.index); print(len(A), "splits"); print(Z.to_string())
