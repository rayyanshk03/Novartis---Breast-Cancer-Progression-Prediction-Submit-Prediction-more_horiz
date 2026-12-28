"""SurvivalPFN on the same splits as check_varied.py, added to its saved ranks.

usage: PFN_PATH=folder python src/check_pfn.py SEED FOLD_REPEATS HALVES SAVED.pkl OUT.pkl [MAX_SPLITS]
"""
import pickle, sys, time, warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold
from data import load
from features import CORE, TRIAL, build
from metric import cindex
from models import rank01
from pfn import PFN, windows_table
from transfer import halves
from varied import varied_table
from wide import build_wide
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    seed, reps, nh = map(int, sys.argv[1:4]); saved = pickle.load(open(sys.argv[4], "rb")); most = int(sys.argv[6]) if len(sys.argv) > 6 else 10 ** 6
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); W = build_wide(d, T); V = varied_table(W); P = windows_table(W, V)
    print("columns", V.shape[1], P.shape[1], "missing", round(float(P.isna().mean().mean()), 3), flush=True)
    X = build(d, T); few = X[list(dict.fromkeys([*CORE, *TRIAL]))]
    inputs = {"pfn_compact": (V, {}), "pfn_windows": (P, {}), "pfn_blanks": (P, {"blanks": True}), "pfn_few": (few, {}), "pfn_orders": (P, {"orders": 4})}
    splits = [("folds", a, b) for r in range(reps) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)] + [("halves", a, b) for a, b in halves(W, nh, seed)]
    out = []
    for (kind, a, b), (k2, b2, p) in list(zip(splits, saved, strict=True))[:most]:
        assert kind == k2 and np.array_equal(b, b2); s = time.time(); p = dict(p)
        for n, (X, m) in inputs.items():
            p[n] = rank01(PFN(**m).fit(X.iloc[a], t[a], e[a]).predict(X.iloc[b]))
        out.append((kind, b, p)); pickle.dump(out, open(sys.argv[5], "wb"))
        print(len(out), kind, *(f"{n} {cindex(t[b], e[b], p[n]):.4f}" for n in inputs), f"{time.time() - s:.0f}s", flush=True)
