"""The progression-free time model added to the ranks saved by check_recency.py, in the trial recipe that scored best in public (Version 7).

usage: python src/check_freetime.py fit SAVED.pkl OUT.pkl      then      python src/check_freetime.py show OUT.pkl [MORE.pkl ...]
"""
import pickle, sys, warnings
import numpy as np, pandas as pd
from adapt import relearn
from data import load
from freetime import FreeTime, physiology, time_table
from metric import cindex
from models import rank01
from wide import build_wide
warnings.filterwarnings("ignore")
NEW = ("kernels", "time", "cat_cox", "by_day", "hazard")


def main():
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); ids = np.arange(len(d))
    if sys.argv[1] == "fit":
        A = pickle.load(open(sys.argv[2], "rb")); X = time_table(d, T); V = X.join(physiology(d, T))
        for i, (kind, b, p) in A.items():
            a = np.setdiff1d(ids, b)
            for n, M in {"free": X, "free_all": V}.items():
                p[n] = rank01(FreeTime().fit(M.iloc[a], t[a], e[a]).predict(M.iloc[b]))
        return pickle.dump(A, open(sys.argv[3], "wb"))
    W = build_wide(d, T); A = {}; rows, corr = [], []
    for f in sys.argv[2:]:
        A.update(pickle.load(open(f, "rb")))
    for kind, b, p in A.values():
        c = lambda v: cindex(t[b], e[b], v); new = rank01(np.mean([p[k] for k in NEW], axis=0)); r = {"kind": kind}
        v7 = rank01(.65 * p["wide"] + .35 * p["cox_trial"]); v9 = rank01(.5 * rank01(.5 * rank01(.5 * p["wide_none"] + .5 * p["compact"]) + .5 * new) + .5 * p["study"])
        done = lambda v: .7 * v + .3 * rank01(relearn(W.iloc[b], v))
        for n in ("free", "free_all"):
            r["alone", n] = c(p[n])
        r["trial V7", "now"] = c(done(v7)); r["registry V9", "now"] = c(v9)
        for n in ("free", "free_all"):
            for s in (.15, .3, .5):
                r["trial V7", f"{n} {s}"] = c(done(rank01((1 - s) * v7 + s * p[n]))) - r["trial V7", "now"]
                r["registry V9", f"{n} {s}"] = c((1 - s) * v9 + s * p[n]) - r["registry V9", "now"]
        rows.append(r); corr.append({n: np.corrcoef(p[n], rank01(m))[0, 1] for n, m in (("free", v7), ("free_all", v9))})
    R = pd.DataFrame(rows); kind = R.pop("kind"); out = {}
    for k in ("folds", "halves"):
        x = R[kind == k]; out[k] = x.mean(); out[k + " won"] = (x > 0).mean()
    Z = pd.DataFrame(out).round(4); Z.index = pd.MultiIndex.from_tuples(Z.index); print(len(A), "splits; agreement with the current ranking", pd.DataFrame(corr).mean().round(3).to_dict()); print(Z.to_string())


if __name__ == "__main__":
    main()
