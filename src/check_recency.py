"""The recency model, and the five kinds of model on its table, added to the ranks saved by check_varied.py.

usage: python src/check_recency.py SEED FOLD_REPEATS HALVES SAVED.pkl OUT.pkl [PART PARTS]
"""
import pickle, sys, warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold
from data import load
from models import rank01
from recency import recency_table, study_model
from transfer import halves
from varied import kernels
from wide import build_wide
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    seed, reps, nh = map(int, sys.argv[1:4]); saved = pickle.load(open(sys.argv[4], "rb")); part, parts = map(int, sys.argv[6:8]) if len(sys.argv) > 7 else (0, 1)
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); W, R = build_wide(d, T), recency_table(d, T)
    splits = [("folds", a, b) for r in range(reps) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)] + [("halves", a, b) for a, b in halves(W, nh, seed)]
    out = {}
    for i, ((kind, a, b), (k2, b2, p)) in enumerate(zip(splits, saved, strict=True)):
        if i % parts != part:
            continue
        assert kind == k2 and np.array_equal(b, b2); p = dict(p)
        for n, m in {"study": study_model(2), "study_kernels": kernels()}.items():
            p[n] = rank01(m.fit(R.iloc[a], t[a], e[a]).predict(R.iloc[b]))
        out[i] = (kind, b, p); pickle.dump(out, open(sys.argv[5], "wb")); print(i, flush=True)
