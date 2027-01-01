"""How did the 50 most similar patients do? After Andrij (aikhmelnytskyy), "Women alike & Five views" (Apache 2.0). Our code.

Columns are split by the table they come from. Forests guess the columns of each block from the other blocks, without looking at outcomes.
Two patients are alike when they often end in the same leaves. A training patient's value only uses patients from other folds.
Blocks follow the source tables and nothing else, so masked codes get no meaning.
"""
import re
import numpy as np
import pandas as pd
from wide import usable

BLOCKS = [("sites", r"^pt_(META|LOC|METALOC|n_sites)"), ("receptors", r"^pt_RECSTATUS"), ("grade", r"^pt_grade"), ("stage", r"^pt_(STAGE|denovo|dx_)"), ("person", r"^pt_(AGE|MENO|eth)"),
          ("therapy", r"^pt_(THERAPY|dose)"), ("med", r"^med_"), ("rad", r"^rad_"), ("sur", r"^sur_"), ("ecog", r"^ECOG"), ("weight", r"^(WEIGHT|BMI)"), ("vitals", r"^(HRTRATE|DIABP|SYSBP)"),
          ("ecg", r"^(QTCFTIME|QTINTERV|RRINTERV|EGHEARTRAT)"), ("quality", r"^SCORE"), ("serious", r"^SAE"), ("events", r"^CTC"), ("history", r"^MH"), ("drugs", r"^CM")]
SAME = [{"vitals", "ecg"}]          # heart rate is in both, so neither may help to guess the other


def block(c): return next((k for k, r in BLOCKS if re.match(r, c)), "rest")


def residual(t, e):
    """Progressed or not, minus what the group's hazard expected by that day. High means earlier than expected."""
    t, e = np.asarray(t, float), np.asarray(e, float); u = np.unique(t[e == 1]); h = np.array([((t == k) & (e == 1)).sum() / (t >= k).sum() for k in u])
    return e - np.r_[0, np.cumsum(h)][np.searchsorted(u, t, side="right")]


class Alike:
    def __init__(self, nearest=50, trees=300, kept=40, seed=0): self.nearest, self.trees, self.kept, self.seed = nearest, trees, kept, seed

    def _x(self, X):
        C = X[self.use].clip(self.lo, self.hi, axis=1); Z = ((C.fillna(self.med) - self.mu) / self.sd).clip(-4, 4)
        return np.hstack([Z.to_numpy(float), X[self.gaps].isna().to_numpy(float)])

    def _leaves(self, X): Z = self._x(X); return np.hstack([f.apply(Z[:, h])[:, :self.kept] for h, f in self.forests])

    def fit(self, X, t, e, folds=5):
        """Sets self.train: the value for each training patient, from the other folds only."""
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.model_selection import StratifiedKFold
        self.use = usable(X, 12); A = X[self.use]; self.lo, self.hi = A.quantile(.01), A.quantile(.99); self.med = A.median().fillna(0)
        C = A.clip(self.lo, self.hi, axis=1).fillna(self.med); self.mu, self.sd = C.mean(), C.std().replace(0, 1); self.gaps = [c for c in self.use if A[c].isna().mean() > .02]
        Z = self._x(X); g = np.array([block(c) for c in [*self.use, *self.gaps]]); n = len(self.use); self.forests = []
        for j, k in enumerate(sorted(set(g[:n]))):
            own = next((s for s in SAME if k in s), {k}); h = np.flatnonzero(~np.isin(g, list(own))); y = Z[:, :n][:, g[:n] == k]
            self.forests.append((h, ExtraTreesRegressor(self.trees, min_samples_leaf=5, max_features=.3, bootstrap=True, n_jobs=-1, random_state=self.seed + j).fit(Z[:, h], y.ravel() if y.shape[1] == 1 else y)))
        self.L = self._leaves(X); self.t, self.e = np.asarray(t, float), np.asarray(e, int); every = np.arange(len(X)); self.train = np.zeros(len(X))
        for a, b in StratifiedKFold(folds, shuffle=True, random_state=1).split(Z, self.e):
            self.train[b] = self._look(self.L[b], a)
        self.every = every; return self

    def _look(self, L, among):
        y = residual(self.t[among], self.e[among]); near = np.array([(row == self.L[among]).sum(1) for row in L])
        return y[np.argsort(-near, axis=1, kind="stable")[:, :self.nearest]].mean(1)

    def predict(self, X): return self._look(self._leaves(X), self.every)
