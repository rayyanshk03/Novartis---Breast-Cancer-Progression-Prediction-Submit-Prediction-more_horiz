"""Do different kinds of model help the submitted recipes? Folds and shifted halves, same patients for all.

usage: python src/check_varied.py SEED FOLD_REPEATS HALVES OUT.pkl      saves held-out ranks so mixes can be compared without refitting
"""
import pickle, sys, warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold
from curves import CURVE_COLUMNS
from data import load
from features import CORE, TRIAL, build
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR
from transfer import halves
from varied import FAMILIES, varied_table
from wide import WidePanel, build_wide
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    seed, reps, nh, path = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int)
    X = build(d, T); W = build_wide(d, T); V = varied_table(W); L = W.drop(columns=[c for c in CURVE_COLUMNS if c in W]); print("compact table", V.shape[1], "columns", flush=True)
    splits = [("folds", a, b) for r in range(reps) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)] + [("halves", a, b) for a, b in halves(W, nh, seed)]
    out = []
    for i, (kind, a, b) in enumerate(splits):
        y, z = t[a], e[a]; p = {k: rank01(f().fit(V.iloc[a], y, z).predict(V.iloc[b])) for k, f in FAMILIES.items()}
        p["wide"] = rank01(WidePanel(2).fit(W.iloc[a], y, z).predict(W.iloc[b])); p["wide_none"] = rank01(WidePanel(2).fit(L.iloc[a], y, z).predict(L.iloc[b]))
        p["cox_trial"] = rank01(PriorCox(1., PRIOR).fit(X[TRIAL].iloc[a], y, z).predict(X[TRIAL].iloc[b]))
        ms = (PriorCox(.3, PRIOR), XGBCox(2, 250, max_depth=2), kernel()); p["compact"] = rank01(np.mean([rank01(m.fit(X[CORE].iloc[a], y, z).predict(X[CORE].iloc[b])) for m in ms], axis=0))
        out.append((kind, b, p)); pickle.dump(out, open(path, "wb")); print(i + 1, "of", len(splits), flush=True)
