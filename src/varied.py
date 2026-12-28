"""Different kinds of ranking model, so that their mistakes differ and an average of them is steadier.

Model types and most settings follow the public Apache 2.0 notebook by prvsiyan ("Breasts and Hope"), which itself credits
caoyupeng (kernel with products, interval hazard, failure-time CatBoost), Roman M (CatBoost Cox) and AlekseiProvorov and
goodpjw2008 (progressed before day h?). Rewritten here, with equal weights and one deliberate change: those notebooks give some
masked codes a clinical meaning. This table does not. Every masked code is a plain number and all products are built alike.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm
from models import rank01
from wide import COUNTS

YEAR = 365.25


def varied_table(W):
    """Compact table from the wide one: disease, earlier treatment that fades with time, ECOG and a few visit summaries."""
    keep = [c for c in W if c.startswith(("pt_", "med_", "rad_n", "rad_RADIOSET", "sur_n", "sur_SURG"))
            or c in ("ECOG_first", "ECOG_last", "ECOG_max", "ECOG_mean", "ECOG_worse", "WEIGHT_pct", "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT")]
    Z = W[keep].copy(); fade = lambda d, tau: (1 / (1 + d.clip(lower=0) / tau)).fillna(0)
    days = {"med_start": W["med_since_last_start"], "med_end": W["med_since_end"], "med_first": W["med_since_first"], "rad_end": W["rad_since_end"], "sur": W["sur_since_end"]}
    back = W["pt_denovo"] == 0
    for k, d in days.items():
        Z[f"log_{k}"] = np.log1p(d.clip(lower=0))
    for tau in (365, 1095):
        Z[f"fade_start{tau}"], Z[f"fade_end{tau}"], Z[f"fade_dx{tau}"] = fade(days["med_start"], tau), fade(days["med_end"], tau), fade(W["pt_dx_days"].where(back), tau)
    Z["fade_rad"], Z["fade_sur"] = fade(days["rad_end"], 730), fade(days["sur"], 730)
    Z["fade_max"] = Z[["fade_start365", "fade_end365", "fade_rad", "fade_sur"]].max(axis=1)
    Z["early_relapse"] = (back & (W["pt_dx_days"] < 5 * YEAR)).astype(float)
    Z["recent_or_failed"] = ((W["med_PTMEDREAS1"] > 0) | (W["med_since_end"] <= 365)).astype(float)
    Z["age_x_meno"] = W["pt_AGEGROUP"] * W["pt_MENOSTAT"]
    good, bad = W[["SCORE1_mean", "SCORE2_mean", "SCORE5_mean"]].mean(axis=1), W[["SCORE3_mean", "SCORE4_mean"]].mean(axis=1)
    Z["q_good"], Z["q_bad"] = good, bad
    Z["pulse_pressure"], Z["shock"], Z["heart_rate"] = W["SYSBP_mean"] - W["DIABP_mean"], W["HRTRATE_mean"] / W["SYSBP_mean"], W["HRTRATE_mean"]
    return Z.drop(columns=[c for c in ("med_since_end", "med_since_first", "med_since_last_start", "pt_dx_days") if c in Z]).replace([np.inf, -np.inf], np.nan)


def full_table(W, codes=True):
    """Every wide column plus the compact table's own ones. codes=False leaves out the many event and drug code columns."""
    V = varied_table(W); F = pd.concat([W, V[[c for c in V if c not in W]]], axis=1)
    return F if codes else F.drop(columns=[c for c in F if c.startswith(COUNTS)])


def lively(X, least=10):
    return [c for c in X if X[c].nunique() > 1 and len(X) - X[c].fillna(0).value_counts().iloc[0] >= least]


class Gauss:
    """Median fill, normal scores for columns with more than ten levels, unit variance, cut at 4."""

    def __init__(self, X):
        self.med = X.median().fillna(0); F = X.fillna(self.med)
        self.levels = {c: np.sort(F[c].to_numpy()) for c in X if F[c].nunique() > 10}
        Z = self._raw(X); self.mu, self.sd = Z.mean(0), Z.std(0); self.sd[self.sd < 1e-6] = np.inf

    def _raw(self, X):
        F = X[self.med.index].fillna(self.med); Z = F.to_numpy(float, copy=True)
        for j, c in enumerate(F):
            if c in self.levels:
                a = self.levels[c]; r = (np.searchsorted(a, Z[:, j], "left") + np.searchsorted(a, Z[:, j], "right")) / 2
                Z[:, j] = norm.ppf(((r + .5) / (len(a) + 1)).clip(1e-3, 1 - 1e-3))
        return Z

    def __call__(self, X):
        return ((self._raw(X) - self.mu) / self.sd).clip(-4, 4)


def _gram(A, B, kind, g):
    p = A.shape[1]
    if kind == "rbf":
        return np.exp(-g * cdist(A, B, "sqeuclidean") / p)
    if kind == "curves":                              # one smooth curve per column plus a straight line
        return (sum(np.exp(-g * (A[:, j, None] - B[None, :, j]) ** 2) for j in range(p)) + A @ B.T) / p
    line = A @ B.T / p                                # products of every pair of columns, all treated alike
    return line + g * line ** 2 + (g * g * line ** 3 if kind == "cubic" else 0)


class KernelRank:
    """Kernel model with a Cox loss, or a loss on pairs ("who progressed first?")."""

    def __init__(self, kind="square", g=.3, lam=.015, pairs=False):
        self.kind, self.g, self.lam, self.pairs = kind, g, lam, pairs

    def fit(self, X, t, e):
        t, e = np.asarray(t, float), np.asarray(e, float); self.cols = lively(X); self.scale = Gauss(X[self.cols]); self.Z = self.scale(X)
        K = _gram(self.Z, self.Z, self.kind, self.g); self.m, self.mm = K.mean(0), K.mean(); K = K - self.m - self.m[:, None] + self.mm
        w, V = np.linalg.eigh(K); k = w > w[-1] * 1e-7; P = V[:, k] * np.sqrt(w[k]); back = V[:, k] / np.sqrt(w[k])
        if self.pairs:
            ok = ((t[:, None] < t[None]) | ((t[:, None] == t[None]) & (e[None] == 0))) & (e[:, None] == 1); n = ok.sum()

            def loss(b):
                h = P @ b; d = h[None] - h[:, None]; q = np.where(ok, 1 / (1 + np.exp(-d.clip(-30, 30))), 0)
                return np.logaddexp(0, d)[ok].sum() / n + .5 * self.lam * b @ b, P.T @ (q.sum(0) - q.sum(1)) / n + self.lam * b
        else:
            o = np.argsort(-t, kind="stable"); P, s, y = P[o], t[o], e[o]; last = np.searchsorted(-s, -s, side="right") - 1; n = y.sum()

            def loss(b):
                h = P @ b; h = h - h.max(); x = np.exp(h); R = np.cumsum(x)[last]; a = np.bincount(last, y / R, len(s))
                return -(y * (h - np.log(R))).sum() / n + .5 * self.lam * b @ b, -(P.T @ (y - x * np.cumsum(a[::-1])[::-1])) / n + self.lam * b
        self.a = back @ minimize(loss, np.zeros(P.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
        return self

    def predict(self, X):
        K = _gram(self.scale(X), self.Z, self.kind, self.g)
        return (K - K.mean(1, keepdims=True) - self.m + self.mm) @ self.a


class CatTime:
    """CatBoost failure-time model, a few seeds and noise levels."""

    def __init__(self, seeds=4): self.seeds = seeds

    def fit(self, X, t, e):
        from catboost import CatBoostRegressor
        self.cols = lively(X); y = np.column_stack([t, np.where(np.asarray(e) == 1, t, -1.)])
        self.m = [CatBoostRegressor(loss_function=f"SurvivalAft:dist=Normal;scale={(.6, .75, .55, .85)[k % 4]}", iterations=600, depth=2, learning_rate=.02, l2_leaf_reg=30, rsm=.35,
                                    subsample=.75, random_seed=100 + k, verbose=False, allow_writing_files=False).fit(X[self.cols].to_numpy(float), y) for k in range(self.seeds)]
        return self

    def predict(self, X): return -np.mean([m.predict(X[self.cols].to_numpy(float)) for m in self.m], axis=0)


class CatCox:
    def __init__(self, seeds=3): self.seeds = seeds

    def fit(self, X, t, e):
        from catboost import CatBoostRegressor
        self.cols = lively(X); y = np.where(np.asarray(e) == 1, t, -np.asarray(t, float))
        self.m = [CatBoostRegressor(loss_function="Cox", iterations=420, depth=4, learning_rate=.035, l2_leaf_reg=12, random_seed=500 + k, verbose=False,
                                    allow_writing_files=False).fit(X[self.cols].to_numpy(float), y) for k in range(self.seeds)]
        return self

    def predict(self, X): return np.mean([m.predict(X[self.cols].to_numpy(float)) for m in self.m], axis=0)


def _yes_no(seed, trees=250, depth=4, l2=12):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=trees, depth=depth, learning_rate=.035, l2_leaf_reg=l2, random_seed=seed, verbose=False, allow_writing_files=False)


class ByDay:
    """Progressed before day h? Patients lost earlier are left out and the others weigh more in return."""

    def __init__(self, days=(180, 250, 350, 450, 600, 800, 1100), seeds=1): self.days, self.seeds = days, seeds

    def fit(self, X, t, e):
        t, e = np.asarray(t, float), np.asarray(e, float); self.cols = lively(X); Z = X[self.cols].to_numpy(float); self.m = []
        u = np.unique(t[e == 0]); G = np.r_[1, np.cumprod([1 - ((t == k) & (e == 0)).sum() / (t >= k).sum() for k in u])]
        for h in self.days:
            early = (e == 1) & (t < h); known = early | (t >= h); w = 1 / G[np.searchsorted(u, np.minimum(t[known], h), side="left")].clip(.2)
            self.m += [_yes_no(s).fit(Z[known], early[known].astype(int), sample_weight=w) for s in range(self.seeds)]
        return self

    def predict(self, X): return np.mean([m.predict_proba(X[self.cols].to_numpy(float))[:, 1] for m in self.m], axis=0)


class Hazard:
    """One row per patient and interval survived so far: does the disease progress in it? Early intervals count more."""
    edges, share = np.array([0, 90, 180, 365, 540, 730, 1095, 1825, np.inf]), np.array([1.2, 1.2, 1.1, 1., .9, .8, .7, .5])

    def __init__(self, settings=((11, 4, 15), (29, 3, 18), (47, 4, 16), (73, 3, 16))): self.settings = settings

    def fit(self, X, t, e):
        s = np.asarray(t, float) - 99; e = np.asarray(e); self.cols = lively(X); who, k = np.nonzero(s[:, None] > self.edges[:-1])
        now = (s[who] <= self.edges[k + 1]) & (e[who] == 1); rows = np.column_stack([X[self.cols].to_numpy(float)[who], k])
        self.m = [_yes_no(seed, 320, depth, l2).fit(rows, now.astype(int)) for seed, depth, l2 in self.settings]
        return self

    def predict(self, X):
        n, K = len(X), len(self.share); rows = np.column_stack([np.tile(X[self.cols].to_numpy(float), (K, 1)), np.repeat(np.arange(K), n)]); out = 0
        for m in self.m:
            free = np.cumprod(1 - m.predict_proba(rows)[:, 1].reshape(K, n).clip(1e-6, 1 - 1e-6), axis=0); out = out + rank01(-self.share @ free)
        return out


class Together:
    """Several models, one vote each."""

    def __init__(self, *models): self.models = models

    def fit(self, X, t, e): [m.fit(X, t, e) for m in self.models]; return self

    def predict(self, X): return np.mean([rank01(m.predict(X)) for m in self.models], axis=0)


def kernels():
    return Together(KernelRank(), KernelRank(pairs=True), KernelRank("cubic", .5, .02), KernelRank("rbf", .2, .004), KernelRank("curves", .5, .015, pairs=True))


FAMILIES = {"kernels": kernels, "time": CatTime, "cat_cox": CatCox, "by_day": ByDay, "hazard": Hazard}
