"""Kumo Tabular on the same splits as check_varied.py, then mixed into the submitted recipes.

usage: KUMO_PATH=folder python src/check_kumo.py fit SEED FOLD_REPEATS HALVES OUT.pkl MEMBERS TABLE [TABLE ...]
       python src/check_kumo.py show RANKS.pkl OUT.pkl      (RANKS.pkl comes from check_freetime.py fit, or from check_base.py)
Rule set before the first run: the table and share are chosen on seed 6100, then run once on seed 7700.
"""
import pickle, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from adapt import relearn
from data import load
from kumo import Kumo, kumo_tables
from recency import recency_table
from varied import full_table
from metric import cindex
from models import rank01
from transfer import halves
from wide import build_wide
warnings.filterwarnings("ignore")
NEW = ("kernels", "time", "cat_cox", "by_day", "hazard"); SHARES = (.15, .3, .5)


def fit(seed, reps, nh, path, members, names):
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); W = build_wide(d, T); M = kumo_tables(d, T, W) | {"recency": recency_table(d, T), "full": full_table(W, codes=False)}; print({n: M[n].shape[1] for n in names}, flush=True)
    splits = [("folds", a, b) for r in range(reps) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)] + [("halves", a, b) for a, b in halves(W, nh, seed)]
    try:
        out = pickle.load(open(path, "rb"))          # carry on after a stop
    except FileNotFoundError:
        out = {}
    order = np.argsort([i % 10 for i in range(len(splits))], kind="stable")       # folds and halves from the start
    for i in order:
        if i in out:
            continue
        kind, a, b = splits[i]; s = time.time()
        p = {n: rank01(Kumo(members, seed=int(i)).fit(M[n].iloc[a], t[a], e[a]).predict(M[n].iloc[b])) for n in names}
        out[i] = (kind, b, p); pickle.dump(out, open(path, "wb")); print(len(out), i, kind, *(f"{n} {cindex(t[b], e[b], p[n]):.4f}" for n in names), f"{time.time() - s:.0f}s", flush=True)


def show(ranks, path):
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); W = build_wide(d, T)
    A, K = pickle.load(open(ranks, "rb")), pickle.load(open(path, "rb")); rows, corr = [], []
    for i in sorted(set(A) & set(K)):
        kind, b, p = A[i]; k2, b2, q = K[i]; assert kind == k2 and np.array_equal(b, b2); q = dict(q)
        if len(q) > 1:
            q["all"] = rank01(np.mean(list(q.values()), axis=0))
        c = lambda v: cindex(t[b], e[b], v); done = lambda v: .7 * rank01(v) + .3 * rank01(relearn(W.iloc[b], rank01(v)))
        v7 = rank01(.65 * p["wide"] + .35 * p["cox_trial"]); v12 = rank01(.7 * v7 + .3 * p["free"])
        r7 = rank01(.5 * p["wide"] + .5 * p["compact"]); base = {"trial V7": (v7, done), "trial V12": (v12, done), "registry V7": (r7, rank01)}; r = {"kind": kind}
        if "study" in p:             # only the full set of ranks has Version 9's models
            new = rank01(np.mean([p[k] for k in NEW], axis=0)); r9 = rank01(.5 * rank01(.5 * rank01(.5 * p["wide_none"] + .5 * p["compact"]) + .5 * new) + .5 * p["study"])
            base["registry V9"] = (r9, rank01)
        for n in q:
            r["alone", n] = c(q[n])
        for m, (v, f) in base.items():
            r[m, "now"] = c(f(v))
            for n in q:
                for s in SHARES:
                    r[m, f"{n} {s}"] = c(f((1 - s) * v + s * q[n])) - r[m, "now"]
        rows.append(r); corr.append({n: np.corrcoef(q[n], v12)[0, 1] for n in q})
    R = pd.DataFrame(rows); kind = R.pop("kind"); out = {}
    for k in ("folds", "halves"):
        x = R[kind == k]; out[k] = x.mean(); out[k + " won"] = (x > 0).mean()
    Z = pd.DataFrame(out).round(4); Z.index = pd.MultiIndex.from_tuples(Z.index)
    print(len(R), "splits; agreement with Version 12's trial ranking", pd.DataFrame(corr).mean().round(3).to_dict()); print(Z.to_string())


if __name__ == "__main__":
    a = sys.argv[2:]
    fit(*map(int, a[:3]), a[3], int(a[4]), a[5:]) if sys.argv[1] == "fit" else show(*a)
