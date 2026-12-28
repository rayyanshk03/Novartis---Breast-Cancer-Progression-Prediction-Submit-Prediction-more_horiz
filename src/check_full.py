"""The five kinds of model on the full table instead of the compact one, added to the ranks saved by check_varied.py.

usage: python src/check_full.py SEED FOLD_REPEATS HALVES SAVED.pkl OUT.pkl [PART PARTS]      PART of PARTS shares the splits between processes
"""
import pickle, sys, time, warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold
from data import load
from models import rank01
from transfer import halves
from varied import FAMILIES, full_table
from wide import build_wide
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    seed, reps, nh = map(int, sys.argv[1:4]); saved = pickle.load(open(sys.argv[4], "rb")); part, parts = map(int, sys.argv[6:8]) if len(sys.argv) > 7 else (0, 1)
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); W = build_wide(d, T)
    inputs = {"all": full_table(W), "core": full_table(W, codes=False)}; print({k: v.shape[1] for k, v in inputs.items()}, flush=True)
    splits = [("folds", a, b) for r in range(reps) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)] + [("halves", a, b) for a, b in halves(W, nh, seed)]
    out = {}
    for i, ((kind, a, b), (k2, b2, p)) in enumerate(zip(splits, saved, strict=True)):
        if i % parts != part:
            continue
        assert kind == k2 and np.array_equal(b, b2); p, took = dict(p), []
        for n, X in inputs.items():
            for k, f in FAMILIES.items():
                s = time.time(); p[f"{k}|{n}"] = rank01(f().fit(X.iloc[a], t[a], e[a]).predict(X.iloc[b])); took.append(f"{k}|{n} {time.time() - s:.0f}s")
        out[i] = (kind, b, p); pickle.dump(out, open(sys.argv[5], "wb")); print(i, *took, flush=True)
