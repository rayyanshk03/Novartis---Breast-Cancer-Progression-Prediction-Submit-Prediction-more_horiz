"""The similar-patients value on the same splits as check_varied.py: alone, and as one more column for the kernel models, next to the same column shuffled.

usage: python src/check_alike.py SEED FOLD_REPEATS HALVES SAVED.pkl OUT.pkl      (SAVED.pkl from check_varied.py)
"""
import pickle, sys, time, warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold
from alike import Alike
from data import load
from metric import cindex
from models import rank01
from transfer import halves
from varied import kernels, varied_table
from wide import build_wide
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    seed, reps, nh = map(int, sys.argv[1:4]); saved = pickle.load(open(sys.argv[4], "rb"))
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(int); W = build_wide(d, T); V = varied_table(W)
    splits = [("folds", a, b) for r in range(reps) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)] + [("halves", a, b) for a, b in halves(W, nh, seed)]
    out = {}
    for i in np.argsort([i % 10 for i in range(len(splits))], kind="stable"):
        (kind, a, b), (k2, b2, p) = splits[i], saved[i]; assert kind == k2 and np.array_equal(b, b2); s = time.time(); r = np.random.default_rng(int(i))
        m = Alike().fit(W.iloc[a], t[a], e[a]); tr, te = m.train, m.predict(W.iloc[b]); A, B = V.iloc[a], V.iloc[b]
        q = {"alike": rank01(te), "kernels": p["kernels"], "kernels_alike": rank01(kernels().fit(A.assign(alike=tr), t[a], e[a]).predict(B.assign(alike=te))),
             "kernels_shuffled": rank01(kernels().fit(A.assign(alike=r.permutation(tr)), t[a], e[a]).predict(B.assign(alike=r.permutation(te))))}
        out[i] = (kind, b, q); pickle.dump(out, open(sys.argv[5], "wb")); print(len(out), i, kind, *(f"{n} {cindex(t[b], e[b], v):.4f}" for n, v in q.items()), f"{time.time() - s:.0f}s", flush=True)
    for k in ("folds", "halves"):
        print(k, {n: round(float(np.mean([cindex(t[b], e[b], q[n]) for kk, b, q in out.values() if kk == k])), 4) for n in q})
