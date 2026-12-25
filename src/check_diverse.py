"""Do new kinds of learner add anything to the current registry mix? Same folds for all."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from data import load
from features import CORE, build
from metric import cindex
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR
from wide import COUNTS, FlaggedCox, WidePanel, build_wide, usable

KW = dict(eta=.02, max_depth=2, subsample=.8, colsample_bynode=.5, min_child_weight=6, reg_lambda=6, nthread=8)


class Horizon:
    """Progressed before day h? One classifier per h; patients lost before h are left out, the rest weighted for that loss."""

    def fit(self, X, t, e):
        import xgboost as xgb
        u = np.unique(t[e == 0]); G = np.cumprod([1 - ((t == k) & (e == 0)).sum() / (t >= k).sum() for k in u])
        surv = lambda s: np.r_[1, G][np.searchsorted(u, s, side="left")].clip(.05)
        self.m = []
        for h in (200, 300, 450, 650, 900):
            known = ((t <= h) & (e == 1)) | (t > h)
            y = (t <= h)[known].astype(float); w = 1 / surv(np.minimum(t, h))[known]
            self.m.append(xgb.train(KW | {"objective": "binary:logistic"}, xgb.DMatrix(X.to_numpy()[known], y, weight=w / w.mean()), 250))
        return self

    def predict(self, X):
        import xgboost as xgb
        return np.mean([rank01(m.predict(xgb.DMatrix(X.to_numpy()))) for m in self.m], axis=0)


class AFT:
    """Boosted log-normal time model, counted from day 99."""

    def fit(self, X, t, e):
        import xgboost as xgb
        d = xgb.DMatrix(X.to_numpy()); s = (t - 99.).clip(.5)
        d.set_float_info("label_lower_bound", s); d.set_float_info("label_upper_bound", np.where(e == 1, s, np.inf))
        self.m = xgb.train(KW | {"objective": "survival:aft", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.}, d, 350)
        return self

    def predict(self, X):
        import xgboost as xgb
        return -self.m.predict(xgb.DMatrix(X.to_numpy()), output_margin=True)


class Pairs(FlaggedCox):
    """Linear score trained directly on 'who progressed first', the thing the metric counts."""

    def fit(self, X, t, e):
        super().fit(X, t, e)
        Z = self._prep(self._frame(X)); ok = ((t[:, None] < t[None]) & (e[:, None] == 1)).astype(float); n = ok.sum()

        def loss(b):
            s = Z @ b; m = s[:, None] - s[None]; p = ok / (1 + np.exp(m))
            return (ok * np.logaddexp(0, -m)).sum() / n + .5 * self.lam * b @ b, -(Z.T @ (p.sum(1) - p.sum(0))) / n + self.lam * b
        self.beta = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x
        return self


d, T = load("data", "train"); X = build(d, T)[CORE]; W = build_wide(d, T); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy()
rows, rho = [], []
for r in range(4):
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=700 + r).split(X, e):
        A, B, y, z = W.iloc[tr], W.iloc[va], t[tr], e[tr]
        core = [c for c in usable(A) if not c.startswith(COUNTS)]
        c = rank01(np.mean([rank01(m.fit(X.iloc[tr], y, z).predict(X.iloc[va])) for m in (PriorCox(.3, PRIOR), XGBCox(seeds=2, rounds=250, max_depth=2), kernel())], axis=0))
        now = rank01(c + rank01(WidePanel(1).fit(A, y, z).predict(B)))
        new = {"horizon": Horizon().fit(A[core], y, z).predict(B[core]), "aft": AFT().fit(A[core], y, z).predict(B[core]),
               "pairs .1": Pairs(.1).fit(A[core], y, z).predict(B[core]), "pairs .3": Pairs(.3).fit(A[core], y, z).predict(B[core])}
        new = {k: rank01(v) for k, v in new.items()}
        p = {"now": now} | new | {f"now + {k}": .7 * now + .3 * v for k, v in new.items()}
        p["now + all"] = .6 * now + .4 * (new["horizon"] + new["aft"] + new["pairs .3"]) / 3
        rows.append({k: cindex(t[va], e[va], q) for k, q in p.items()}); rho.append({k: np.corrcoef(now, v)[0, 1] for k, v in new.items()})
cv = pd.DataFrame(rows)
print(pd.DataFrame({"cv": cv.mean(), "gain": cv.sub(cv["now"], axis=0).mean(), "folds_won": cv.gt(cv["now"], axis=0).mean(), "corr_with_now": pd.DataFrame(rho).mean()}).round(4).to_string())
