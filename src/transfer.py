"""Five ideas about registry-to-trial shift, each swapped into the submitted trial recipe.

Models train on clean patients and rank the held-out ones under several recording habits:
fewer visits, missing tables, thinner counts, incomplete history. `sparse>clean` thins the training
patients instead, because a trial follows people more closely than a registry does.
These are invented stress tests. They do not show what the real trial patients look like.
"""
import sys, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold
from curves import CURVE, curve_stats, shrink
from data import load
from features import TRIAL, build
from metric import cindex
from models import PriorCox, ResidualModel, XGBCox, _cox_loss, rank01
from priors import PRIOR
from wide import CLINICAL_PARTS, COUNTS, MEASURES, FlaggedCox, build_wide, usable
warnings.filterwarnings("ignore")

XGB = dict(eta=.02, max_depth=2, subsample=.8, colsample_bytree=1, colsample_bynode=.5, min_child_weight=6, reg_lambda=6)


# ---- recording habits -------------------------------------------------------------------------
def corrupt(main, tabs, kind, seed):
    r = np.random.default_rng(seed); main, tabs = main.copy(), dict(tabs)
    if kind == "visits":                                        # lose 40% of visits after day 0
        for n, (day, _) in MEASURES.items():
            d = tabs[n]; tabs[n] = d[(d[day] <= 0) | (r.random(len(d)) > .4)]
    if kind == "tables":                                        # each patient loses each table with chance 30%
        for n in MEASURES:
            gone = set(main.USUBJID[r.random(len(main)) < .3]); tabs[n] = tabs[n][~tabs[n].USUBJID.isin(gone)]
    if kind == "counts":                                        # 60% of recorded items survive
        for c in [c for c in main if c.startswith(COUNTS) or c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT")]:
            main[c] = r.binomial(main[c].fillna(0).astype(int), .6).astype(float)
    if kind == "history":                                       # 30% of earlier treatments are not written down
        for n in ("PriorMED", "PriorRAD", "PriorSUR"):
            tabs[n] = tabs[n][r.random(len(tabs[n])) > .3]
    return main, tabs


# ---- idea 2, shrunken trajectories, lives in curves.py ----------------------------------------


# ---- idea 3: order and spacing of earlier treatment -------------------------------------------
def timeline(main, tabs):
    rows = {}; rad, sur = tabs["PriorRAD"].groupby("USUBJID").RADIOSTARTDAY, tabs["PriorSUR"].groupby("USUBJID").SURGERYDAY
    for k, g in tabs["PriorMED"].groupby("USUBJID"):
        g = g.dropna(subset=["PTMEDSTARTDAY"]).sort_values("PTMEDSTARTDAY"); done = g.dropna(subset=["PTMEDENDDAY"]); done = done[done.PTMEDENDDAY <= 0]
        if not len(g): continue
        f = {"recent_starts": (g.PTMEDSTARTDAY > -365).sum(), "density": len(g) / max(-g.PTMEDSTARTDAY.min() / 365, .5)}
        L = np.log1p((done.PTMEDENDDAY - done.PTMEDSTARTDAY).clip(lower=0)).to_numpy()
        if len(L):
            f |= {"dur_median": np.median(L), "dur_last": L[-1]}
            if len(L) > 1: f |= {"dur_ratio": L[-1] - L[-2], "dur_trend": np.polyfit(np.arange(len(L)), L, 1)[0]}
            merged, gaps = [], []                               # overlapping records count once
            for a, b in zip(done.PTMEDSTARTDAY, done.PTMEDENDDAY.clip(lower=done.PTMEDSTARTDAY)):
                if merged and a <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], b)
                else:
                    if merged: gaps.append(a - merged[-1][1])
                    merged.append([a, b])
            cover = sum(b - a for a, b in merged); f |= {"episodes": len(merged), "covered": cover / max(-merged[0][0], 30)}
            if gaps: f |= {"gap_median": np.median(gaps), "gap_longest": max(gaps)}
        kinds = sorted([(v, "m") for v in g.PTMEDSTARTDAY] + [(v, "r") for v in (rad.get_group(k).dropna() if k in rad.groups else [])]
                       + [(v, "s") for v in (sur.get_group(k).dropna() if k in sur.groups else [])])
        f["switches"] = sum(a[1] != b[1] for a, b in zip(kinds, kinds[1:])); rows[k] = f
    return pd.DataFrame.from_dict(rows, orient="index").reindex(main.USUBJID).add_prefix("med_tl_").astype(float)


# ---- idea 4: shares instead of raw counts -----------------------------------------------------
def shares(W, a=.5):
    out = {}
    for p in COUNTS:
        c = [k for k in W if k.startswith(p)]
        if not c: continue
        x = W[c].to_numpy(); n = x.sum(1, keepdims=True); q = (x + a) / (n + a * len(c))
        out |= {f"{k}_share": q[:, j] for j, k in enumerate(c)}
        out |= {f"{p}entropy": -(q * np.log(q)).sum(1), f"{p}kinds": (x > 0).sum(1).astype(float), f"{p}top": q.max(1)}
    return pd.DataFrame(out, index=W.index)


# ---- idea 1: the same patient seen on fewer days should get the same score --------------------
class SteadyCox(FlaggedCox):
    def __init__(self, lam, views, weight):
        super().__init__(lam); self.views, self.w = views, weight

    def fit(self, X, time, event, weight=None):
        super().fit(X, time, event); Z = self._prep(self._frame(X)); M = 0
        for V in self.views:
            D = Z - self._prep(self._frame(V)); M = M + D.T @ D / len(Z) / len(self.views)
        o = np.argsort(-time, kind="stable"); s = time[o]; end = np.searchsorted(-s, -s, side="right") - 1

        def loss(b):
            f, g = _cox_loss(b, Z[o], end, event[o].astype(float), 0 * b, self.lam); return f + .5 * self.w * b @ M @ b, g + self.w * M @ b
        self.beta = minimize(loss, self.beta, jac=True, method="L-BFGS-B").x
        return self


# ---- idea 5: pair ranking, with or without weights for lost follow-up -------------------------
class Pairs(FlaggedCox):
    def __init__(self, lam, ipcw):
        super().__init__(lam); self.ipcw = ipcw

    def fit(self, X, t, e, weight=None):
        super().fit(X, t, e); Z = self._prep(self._frame(X)); w = e.astype(float)
        if self.ipcw:
            u = np.unique(t[e == 0]); G = np.cumprod([1 - ((t == k) & (e == 0)).sum() / (t >= k).sum() for k in u])
            w = w / np.r_[1, G][np.searchsorted(u, t, side="left")].clip(.2) ** 2
        ok = (t[:, None] < t[None]) * w[:, None]; n = ok.sum()

        def loss(b):
            s = Z @ b; m = s[:, None] - s[None]; p = ok / (1 + np.exp(m))
            return (ok * np.logaddexp(0, -m)).sum() / n + .5 * self.lam * b @ b, -(Z.T @ (p.sum(1) - p.sum(0))) / n + self.lam * b
        self.beta = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x
        return self


# ---- one place that knows the submitted recipe ------------------------------------------------
SEEDS = 1


def trees(leaf=18): return ResidualModel(ExtraTreesRegressor(800, min_samples_leaf=leaf, max_features=.3, n_jobs=-1, random_state=0))


def panel(W, t, e, cox=None, weight=None, leaf=18, use=None):
    """The four members of wide.WidePanel, returned one by one so that unchanged members are fitted once."""
    use = use or usable(W); core = [c for c in use if not c.startswith(COUNTS)]; clin = [c for c in core if c.startswith(CLINICAL_PARTS)]
    return [(c, m.fit(W[c], t, e, weight)) for c, m in
            ((core, cox or FlaggedCox(2.)), (use, XGBCox(SEEDS, 380, **XGB)), (core, trees(leaf)), (clin, XGBCox(SEEDS, 300, **XGB)))]


def blend(votes, compact): return .65 * rank01(np.mean([rank01(v) for v in votes], axis=0)) + .35 * rank01(compact)


class View:
    def __init__(self, main, tabs):
        self.X = build(main, tabs)[TRIAL].reset_index(drop=True); self.W = build_wide(main, tabs).reset_index(drop=True)
        self.S = curve_stats(main, tabs); self.L = timeline(main, tabs).reset_index(drop=True); self.P = shares(self.W)


IDEAS = ["no blank flags", "no extremes", "steady Cox 10", "thinned copies", "shrunk slopes", "shrunk curves", "timeline", "shares added", "shares only", "pairs", "pairs ipcw"]


def split_scores(src, targets, extra, t, e, a, b, ideas=IDEAS, y=None, z=None, raw=False):
    """Fit on src[a], rank every target view of b. Returns {view: {idea: C}}."""
    y, z = (t[a], e[a]) if y is None else (y, z); A = src.W.iloc[a]; use = usable(A); core = [c for c in use if not c.startswith(COUNTS)]
    base = panel(A, y, z); comp = PriorCox(1., PRIOR).fit(src.X.iloc[a], y, z)
    curve = [c for c in core if any(c == f"{m}_{s}" for _, cs in MEASURES.values() for m in [*cs, "BMI"] for s in CURVE)]
    ebA = shrink({k: v[a] for k, v in src.S.items()}, {k: v[a] for k, v in src.S.items()}).set_index(A.index); F = {}
    if "no blank flags" in ideas: F["no blank flags"] = PlainCox(2.).fit(A[core], y, z)
    if "no extremes" in ideas: F["no extremes"] = panel(A.drop(columns=[c for c in curve if c.endswith(("_min", "_max"))]), y, z)
    if "steady Cox 10" in ideas: F["steady Cox 10"] = SteadyCox(2., [v.W[core].iloc[a] for v in extra], 10.).fit(A[core], y, z)
    if "thinned copies" in ideas:
        k = 1 + len(extra); F["thinned copies"] = panel(pd.concat([A] + [v.W.iloc[a] for v in extra], ignore_index=True), np.tile(y, k), np.tile(z, k), weight=np.full(k * len(a), 1 / k), leaf=18 * k, use=use)
    slopes = [c for c in curve if c.endswith("_slope")]
    if "shrunk slopes" in ideas: F["shrunk slopes"] = panel(A.drop(columns=slopes).join(ebA.filter(like="_eb_slope")), y, z)
    if "shrunk curves" in ideas: F["shrunk curves"] = panel(A.drop(columns=curve).join(ebA), y, z)
    if "timeline" in ideas: F["timeline"] = panel(A.join(src.L.iloc[a]), y, z)
    P = src.P.iloc[a]; P = P[[c for c in P if P[c].nunique() > 1 and (c[:-6] in use or not c.endswith("_share"))]]
    raws = [c for c in use if c.startswith(COUNTS)]
    if "shares added" in ideas: F["shares added"] = XGBCox(SEEDS, 380, **XGB).fit(A[use].join(P), y, z)
    if "shares only" in ideas: F["shares only"] = XGBCox(SEEDS, 380, **XGB).fit(A[use].drop(columns=raws).join(P), y, z)
    for k in ("pairs", "pairs ipcw"):
        if k in ideas: F[k] = Pairs(.3, k.endswith("ipcw")).fit(A[core], y, z)
    out = {}
    for n, v in targets.items():
        B = v.W.iloc[b]; vote = [m.predict(B[c]) for c, m in base]; c0 = comp.predict(v.X.iloc[b]); q = {"now": blend(vote, c0)}
        Q = v.P.iloc[b]; eb = shrink({k: s[a] for k, s in src.S.items()}, {k: s[b] for k, s in v.S.items()}).set_index(B.index) if {"shrunk slopes", "shrunk curves"} & set(ideas) else None
        J = {"shrunk slopes": eb, "shrunk curves": eb, "timeline": v.L.iloc[b]}
        for k, m in F.items():
            if k in ("no blank flags", "steady Cox 10"): q[k] = blend([m.predict(B[core]), *vote[1:]], c0)
            elif k.startswith("shares"):
                keep = use if k == "shares added" else [c for c in use if c not in raws]
                q[k] = blend([vote[0], m.predict(B[keep].join(Q[P.columns])), *vote[2:]], c0)
            elif k.startswith("pairs"): q[k] = blend([*vote, m.predict(B[core])], c0)
            else:
                R = B if J.get(k) is None else B.join(J[k]); q[k] = blend([mm.predict(R[c]) for c, mm in m], c0)
        out[n] = q if raw else {k: cindex(t[b], e[b], s) for k, s in q.items()}
    return out


class PlainCox(PriorCox):
    """The same clipped ridge Cox without the blank flags."""

    def fit(self, X, time, event, weight=None):
        self.lo, self.hi = X.quantile(.01), X.quantile(.99); return super().fit(X.clip(self.lo, self.hi, axis=1), time, event, weight)

    def predict(self, X): return super().predict(X.clip(self.lo, self.hi, axis=1))


def halves(W, k, seed):
    """Split patients in two along random directions, so the two groups differ."""
    r = np.random.default_rng(seed); core = [c for c in usable(W) if not c.startswith(COUNTS)]
    Z = W[core].rank().fillna(len(W) / 2); Z = ((Z - Z.mean()) / Z.std()).to_numpy(); out = []
    for _ in range(k):
        o = np.argsort(Z @ r.normal(size=Z.shape[1])); h = len(o) // 2; out.append((np.sort(o[:h]), np.sort(o[h:])))
    return out


def table(rows):
    """rows: list of (test, {idea: C}). Mean gain over `now` per test, then over the shifted tests."""
    R = pd.DataFrame([r for _, r in rows]); g = R.sub(R["now"], axis=0).drop(columns="now"); k = pd.Series([n for n, _ in rows])
    T = g.groupby(k).mean().T[list(dict.fromkeys(k))]; w = (g > 0).groupby(k).mean().T
    shift = [c for c in T if c != "folds"]; T["shift mean"] = T[shift].mean(axis=1); T["worst"] = T[shift].min(axis=1); T["wins"] = w.mean(axis=1)
    T.loc["(now, C)"] = pd.concat([R["now"].groupby(k).mean(), pd.Series({"shift mean": R["now"][k != "folds"].mean()})]).reindex(T.columns)
    return T.round(4)


if __name__ == "__main__":
    seed, reps = int(sys.argv[1]), int(sys.argv[2]); ideas = sys.argv[3].split(",") if len(sys.argv) > 3 else IDEAS
    d, T = load("data", "train"); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy(); clean = View(d, T)
    targets = {"clean": clean} | {k: View(*corrupt(d, T, k, seed + i)) for i, k in enumerate(("visits", "tables", "counts", "history"))}
    thin = [View(*corrupt(d, T, "visits", seed + 50 + i)) for i in range(2)]; sparse, *again = [View(*corrupt(*corrupt(d, T, "visits", seed + 60), "visits", seed + 61 + i)) if i else View(*corrupt(d, T, "visits", seed + 60)) for i in range(3)]
    rows = []
    for a, b in [s for r in range(reps) for s in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(t, e)]:
        for n, r in split_scores(clean, targets, thin, t, e, a, b, ideas).items(): rows.append(("folds" if n == "clean" else n, r))
        print(len(rows), flush=True)
    for a, b in halves(clean.W, 5 * reps, seed):
        rows.append(("halves", split_scores(clean, {"clean": clean}, thin, t, e, a, b, ideas)["clean"]))
        rows.append(("sparse>clean", split_scores(sparse, {"clean": clean}, again, t, e, a, b, ideas)["clean"]))
        cut = 500.; y, z = np.minimum(t[a], cut), np.where(t[a] > cut, 0, e[a])                 # training follow-up stops early
        rows.append(("short follow-up", split_scores(clean, {"clean": clean}, thin, t, e, a, b, ideas, y, z)["clean"]))
        print(len(rows), flush=True)
    print(table(rows).to_string())
