"""Held-out ranks of only the models inside Versions 7 and 12, on the same splits as check_varied.py. Much quicker than the full set.

usage: python src/check_base.py SEED FOLD_REPEATS HALVES OUT.pkl
"""
import os, pickle, sys, warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold
from data import load
from features import CORE, TRIAL, build
from freetime import FreeTime, time_table
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR
from transfer import halves
from wide import WidePanel, build_wide
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    seed, reps, nh = map(int, sys.argv[1:4]); path, part = sys.argv[4], sys.argv[4] + ".part"
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); X = build(d, T); W = build_wide(d, T); F = time_table(d, T)
    splits = [("folds", a, b) for r in range(reps) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)] + [("halves", a, b) for a, b in halves(W, nh, seed)]
    out = pickle.load(open(part, "rb")) if os.path.exists(part) else {}
    for i, (kind, a, b) in enumerate(splits):
        if i in out:
            continue
        g = lambda m, M: rank01(m.fit(M.iloc[a], t[a], e[a]).predict(M.iloc[b]))
        p = {"wide": g(WidePanel(2), W), "cox_trial": g(PriorCox(1., PRIOR), X[TRIAL]), "free": g(FreeTime(), F)}
        p["compact"] = rank01(np.mean([g(m, X[CORE]) for m in (PriorCox(.3, PRIOR), XGBCox(2, 250, max_depth=2), kernel())], axis=0))
        out[i] = (kind, b, p); pickle.dump(out, open(part, "wb")); print(len(out), "of", len(splits), flush=True)
    os.replace(part, path)
