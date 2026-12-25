"""Ridge Cox that shrinks toward published risk directions, plus boosted Cox trees."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def _cox_loss(beta, X, tie_end, event, prior, lam, weight=1.0):
    """`event` is already multiplied by the patient weight."""
    eta = X @ beta
    c = eta.max()
    w = weight * np.exp(eta - c)
    cs = np.cumsum(w)[tie_end]                 # risk set: everyone with time >= t_i (Breslow)
    n = event.sum()
    ll = (event * (eta - c - np.log(cs))).sum()
    a = np.zeros(len(eta))
    np.add.at(a, tie_end, event / cs)
    grad = X.T @ (event - w * np.cumsum(a[::-1])[::-1])
    d = beta - prior
    return -ll / n + 0.5 * lam * d @ d, -grad / n + lam * d


class PriorCox:
    """Cox model with penalty lam * |beta - prior|^2. prior = 0 is ordinary ridge."""

    def __init__(self, lam=0.1, prior=None):
        self.lam, self.prior = lam, prior or {}

    def _prep(self, X):
        Z = (X[self.cols].fillna(self.med) - self.mu) / self.sd
        return Z.clip(-4, 4).to_numpy()

    def fit(self, X, time, event, weight=None):
        self.cols = list(X.columns)
        self.med = X.median().fillna(0)
        F = X.fillna(self.med)
        self.mu, self.sd = F.mean(), F.std().replace(0, 1.0)
        o = np.argsort(-np.asarray(time, float), kind="stable")
        t = np.asarray(time, float)[o]
        w = np.ones(len(o)) if weight is None else np.asarray(weight, float)[o]
        e = np.asarray(event, float)[o] * w
        end = np.searchsorted(-t, -t, side="right") - 1
        # priors are log hazard ratios per raw unit; put them on the standardised scale
        p = np.array([self.prior.get(c, 0.0) for c in self.cols]) * self.sd.to_numpy()
        res = minimize(_cox_loss, p.copy(), args=(self._prep(X)[o], end, e, p, self.lam, w),
                       jac=True, method="L-BFGS-B")
        self.beta = res.x
        return self

    def predict(self, X):
        return self._prep(X) @ self.beta


class XGBCox:
    def __init__(self, seeds=5, rounds=250, **kw):
        self.seeds, self.rounds = seeds, rounds
        self.params = dict(objective="survival:cox", eta=0.03, max_depth=3, min_child_weight=10,
                           subsample=0.7, colsample_bytree=0.3, reg_lambda=10, nthread=8) | kw

    def fit(self, X, time, event, weight=None):
        import xgboost as xgb
        y = np.where(np.asarray(event) == 1, time, -np.asarray(time, float))
        d = xgb.DMatrix(X.to_numpy(), label=y, weight=weight)
        self.m = [xgb.train(self.params | {"seed": s}, d, self.rounds) for s in range(self.seeds)]
        return self

    def predict(self, X):
        import xgboost as xgb
        d = xgb.DMatrix(X.to_numpy())
        return np.mean([m.predict(d, output_margin=True) for m in self.m], axis=0)


def null_residual(time, event):
    """Martingale residual with no covariates: events minus expected events."""
    t, e = np.asarray(time, float), np.asarray(event, float)
    u = np.unique(t[e == 1])
    haz = np.array([((t == k) & (e == 1)).sum() / (t >= k).sum() for k in u])
    return e - np.r_[0, np.cumsum(haz)][np.searchsorted(u, t, side="right")]


class ResidualModel:
    """Any regressor fitted to null martingale residuals (more events than expected = high risk)."""

    def __init__(self, reg):
        self.reg = reg

    def fit(self, X, time, event, weight=None):
        self.med = X.median().fillna(0)
        kw = {} if weight is None else {"sample_weight": weight}
        self.reg.fit(X.fillna(self.med).to_numpy(), null_residual(time, event), **kw)
        return self

    def predict(self, X):
        return self.reg.predict(X.fillna(self.med).to_numpy())


def extra_trees(leaf=15):
    from sklearn.ensemble import ExtraTreesRegressor
    return ResidualModel(ExtraTreesRegressor(500, min_samples_leaf=leaf, max_features=0.3, n_jobs=-1, random_state=0))


def kernel(gamma=0.01, C=0.3):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    return ResidualModel(make_pipeline(StandardScaler(), SVR(C=C, gamma=gamma, epsilon=0.1)))


def rank01(x):
    return rankdata(x) / len(x)
