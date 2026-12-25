"""Second look at shrunken trajectories, on splits that played no part in picking them.

Controls: `three raw` keeps mean, slope and last value without shrinking; `no curves` drops the
measurements from the wide panel. If those do as well, the gain comes from having fewer columns.
`registry` rows use the registry recipe instead of the trial recipe.
"""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from curves import CURVE_COLUMNS as ALL, shrink
from data import load
from features import CORE, build
from metric import cindex
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR
from transfer import SteadyCox, View, blend, corrupt, halves, panel
from wide import COUNTS, usable



def scores(v, src, thin, C, t, e, a, b, y=None):
    """Predictions for patients b. Trial recipe unless the name starts with `registry`."""
    y, z = (t[a], e[a]) if y is None else y; A, B = src.W.iloc[a], v.W.iloc[b]; curve = [c for c in ALL if c in A]
    S = {k: s[a] for k, s in src.S.items()}; part = lambda w, i: shrink(S, {k: s[i] for k, s in w.S.items()}).set_index(w.W.index[i])
    P, Q = A.drop(columns=curve).join(part(src, a)), B.drop(columns=curve).join(part(v, b))
    three = [c for c in curve if not c.endswith(("_mean", "_slope", "_last"))]
    M = {"now": (panel(A, y, z), B), "curves": (panel(P, y, z), Q), "three raw": (panel(A.drop(columns=three), y, z), B),
         "no curves": (panel(A.drop(columns=curve), y, z), B)}
    comp = PriorCox(1., PRIOR).fit(src.X.iloc[a], y, z).predict(v.X.iloc[b])
    vote = {k: [m.predict(D[c]) for c, m in ms] for k, (ms, D) in M.items()}; out = {k: blend(w, comp) for k, w in vote.items()}
    core = [c for c in usable(P) if not c.startswith(COUNTS)]
    steady = SteadyCox(2., [w.W.iloc[a].drop(columns=curve).join(part(w, a))[core] for w in thin], 10.).fit(P[core], y, z)
    out["curves + steady Cox"] = blend([steady.predict(Q[core]), *vote["curves"][1:]], comp)
    if C is not None:
        small = np.mean([rank01(m.fit(C.iloc[a], y, z).predict(C.iloc[b])) for m in (PriorCox(.3, PRIOR), XGBCox(2, 250, max_depth=2), kernel())], axis=0)
        for k in ("now", "curves"): out[f"registry {k}"] = .5 * rank01(np.mean([rank01(q) for q in vote[k]], axis=0)) + .5 * rank01(small)
    return out


if __name__ == "__main__":
    seed, reps = int(sys.argv[1]), int(sys.argv[2]); d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy()
    v = View(d, T); C = build(d, T)[CORE].reset_index(drop=True); thin = [View(*corrupt(d, T, "visits", seed + 50 + i)) for i in range(2)]
    first = corrupt(d, T, "visits", seed + 60); sparse = View(*first); again = [View(*corrupt(*first, "visits", seed + 61 + i)) for i in range(2)]
    rows, oof = [], []; c = lambda b, p: {k: cindex(t[b], e[b], q) for k, q in p.items()}
    for r in range(reps):
        o = {}
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e):
            p = scores(v, v, thin, C, t, e, a, b); rows.append(("folds", c(b, p)))
            for k, q in p.items(): o.setdefault(k, np.zeros(len(t)))[b] = rank01(q)
        oof.append(o); print("folds", r, flush=True)
    for a, b in halves(v.W, 5 * reps, seed):
        rows.append(("halves", c(b, scores(v, v, thin, None, t, e, a, b)))); rows.append(("sparse>clean", c(b, scores(v, sparse, again, None, t, e, a, b))))
        y = np.minimum(t[a], 500.), np.where(t[a] > 500, 0, e[a]); rows.append(("short follow-up", c(b, scores(v, v, thin, None, t, e, a, b, y))))
    print("halves done", flush=True)
    R = pd.DataFrame([r for _, r in rows]); k = pd.Series([n for n, _ in rows]); G = R.filter(regex="^(?!registry)").sub(R["now"], axis=0).drop(columns="now")
    G["registry curves"] = R["registry curves"] - R["registry now"]
    print("now", R[["now", "registry now"]].groupby(k).mean().round(4).to_string()); print(G.groupby(k).mean().T.round(4).to_string())
    print("share of splits won"); print(G.groupby(k).agg(lambda s: (s.dropna() > 0).mean() if s.notna().any() else np.nan).T.round(2).to_string())
    g = np.random.default_rng(seed); D = {n: [] for n in ("curves", "registry curves", "curves - three raw", "curves - no curves")}
    for _ in range(400):                       # patients, not pairs, are resampled
        i = g.integers(0, len(t), len(t)); f = lambda k: np.mean([cindex(t[i], e[i], o[k][i]) for o in oof]); h = f("curves")
        for n, x in zip(D, (h - f("now"), f("registry curves") - f("registry now"), h - f("three raw"), h - f("no curves"))): D[n].append(x)
    for n, x in D.items(): print(f"{n}: patient bootstrap {np.mean(x):+.4f}, 95% {np.quantile(x, .025):+.4f} to {np.quantile(x, .975):+.4f}")
