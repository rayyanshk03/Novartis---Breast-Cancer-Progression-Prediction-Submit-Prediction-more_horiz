"""Bold ideas, tried on ordinary folds and on shifted patient groups. Everything is compared with `now`."""
import sys, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold
from data import load
from experiment import transfer_splits
from features import TRIAL, build
from metric import cindex
from models import PriorCox, null_residual, rank01
from priors import PRIOR
from wide import COUNTS, FlaggedCox, WidePanel, build_wide, usable
warnings.filterwarnings("ignore")


def t2_loss(p, Z, y, e, lam):
    """Censored regression of log time with Student-t (2 df) errors: early surprises pull less than in a Cox model."""
    b, a, ls = p[:-2], p[-2], p[-1]; s = np.exp(ls); z = (y - Z @ b - a) / s; q = np.sqrt(2 + z * z)
    nll = np.where(e == 1, 1.5 * np.log1p(z * z / 2) + np.log(2 * np.sqrt(2)) + ls, np.log(q) + np.log(q + z))
    g = np.where(e == 1, 3 * z / (2 + z * z), (q + z) / (q * q))                      # d nll / dz
    n = len(y); dz = g
    db = -(Z.T @ dz) / s / n + lam * b; da = -dz.sum() / s / n; dl = ((e == 1).sum() - (dz * z).sum()) / n
    return nll.mean() + .5 * lam * b @ b, np.r_[db, da, dl]


class StudentT(FlaggedCox):
    def __init__(self, lam=.3, poly=False):
        super().__init__(lam); self.poly = poly

    def _z(self, X):
        Z = self._prep(self._frame(X))
        return Z if not self.poly else ((Z @ self.B.T / Z.shape[1] + 1) ** 2 - 1) @ self.U

    def fit(self, X, t, e):
        super().fit(X, t, e)
        if self.poly:                                   # quadratic kernel, written out on its leading directions
            self.B = self._prep(self._frame(X)); K = (self.B @ self.B.T / self.B.shape[1] + 1) ** 2 - 1
            w, V = np.linalg.eigh(K); k = w > w.max() * 1e-4; self.U = V[:, k] / np.sqrt(w[k])
        Z = self._z(X); y = np.log(t)
        self.b = minimize(t2_loss, np.r_[np.zeros(Z.shape[1]), y.mean(), np.log(y.std())], args=(Z, y, e, self.lam), jac=True,
                          method="L-BFGS-B", options={"maxiter": 500}).x[:-2]
        return self

    def predict(self, X):
        return -self._z(X) @ self.b


def factorized(A, t, e, B):
    """CIBMTR winner's split: will it happen at all, and how early if it does."""
    import xgboost as xgb
    kw = dict(eta=.02, max_depth=2, subsample=.8, colsample_bynode=.5, min_child_weight=6, reg_lambda=6, nthread=8)
    d, k = xgb.DMatrix(B.to_numpy()), e == 1
    p = xgb.train(kw | {"objective": "binary:logistic"}, xgb.DMatrix(A.to_numpy(), e), 250).predict(d)
    early = -xgb.train(kw, xgb.DMatrix(A.to_numpy()[k], np.argsort(np.argsort(t[k])) / k.sum()), 250).predict(d)
    return rank01(p) + .5 * rank01(early)


def subset_cox(A, t, e, B, n=60, seed=0):
    """DREAM prostate winner's shape: many penalised Cox models on random patients and columns."""
    r = np.random.default_rng(seed); out = 0; c = np.array(A.columns)
    for _ in range(n):
        i = r.choice(len(A), int(.6 * len(A)), replace=False); j = list(r.choice(c, int(.35 * len(c)), replace=False))
        out = out + rank01(FlaggedCox(float(r.choice([.5, 1, 2]))).fit(A[j].iloc[i], t[i], e[i]).predict(B[j]))
    return out


def pseudo(A, t, e, B, base, share=.5, rounds=2):
    """Label the target patients with the current ranking, train on both groups, repeat."""
    y = null_residual(t, e); s = np.sort(y); p = base; med = A.median().fillna(0)
    F, G = A.fillna(med), B.fillna(med)
    for r in range(rounds):
        g = np.quantile(s, (rank01(p) - .5 / len(p)).clip(0, 1)) * .5
        w = np.r_[np.ones(len(F)), np.full(len(G), share * len(F) / len(G))]
        m = ExtraTreesRegressor(500, min_samples_leaf=12, max_features=.3, n_jobs=-1, random_state=r)
        p = rank01(m.fit(pd.concat([F, G]), np.r_[y, g], sample_weight=w).predict(G)) * .5 + base * .5
    return p


def distil(B, base):
    """Learn the current ranking from the target patients alone, so columns unseen in training can take part."""
    c = [k for k in B if B[k].nunique() > 1]; Z = B[c].fillna(B[c].median()); Z = ((Z - Z.mean()) / Z.std()).clip(-4, 4).to_numpy()
    y = base - base.mean()
    return Z @ np.linalg.solve(Z.T @ Z + len(Z) * .3 * np.eye(Z.shape[1]), Z.T @ y)


def run(X, W, t, e, a, b):
    A, B, y, z = W.iloc[a], W.iloc[b], t[a], e[a]
    use = usable(A); core = [c for c in use if not c.startswith(COUNTS)]; C, D = A[core], B[core]
    comp = rank01(PriorCox(1., PRIOR).fit(X[TRIAL].iloc[a], y, z).predict(X[TRIAL].iloc[b]))
    now = rank01(.65 * rank01(WidePanel(1).fit(A, y, z).predict(B)) + .35 * comp)
    q = {"student-t linear": StudentT(.1).fit(C, y, z).predict(D), "student-t quadratic": StudentT(.01, True).fit(C, y, z).predict(D),
         "event x time": factorized(C, y, z, D), "random-subset Cox": subset_cox(C, y, z, D),
         "pseudo-labels": pseudo(C, y, z, D, now), "distil on target": distil(B, now)}
    q = {k: rank01(v) for k, v in q.items()}
    p = {"now": now} | q | {f"now + {k}": .7 * now + .3 * v for k, v in q.items()}
    p["now + all six"] = .5 * now + .5 * np.mean(list(q.values()), axis=0)
    return {k: cindex(t[b], e[b], v) for k, v in p.items()}


if __name__ == "__main__":
    d, T = load("data", "train"); X = build(d, T); W = build_wide(d, T); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy()
    r0 = np.random.default_rng(1); Z = r0.normal(size=(60, 4)); y0 = r0.normal(size=60); e0 = r0.integers(0, 2, 60); p0 = r0.normal(size=6) * .3
    num = [(t2_loss(p0 + h, Z, y0, e0, .1)[0] - t2_loss(p0 - h, Z, y0, e0, .1)[0]) / 2e-5 for h in np.eye(6) * 1e-5]
    err = np.abs(np.array(num) - t2_loss(p0, Z, y0, e0, .1)[1]).max(); print("gradient error", err)
    if err > 1e-5: sys.exit("fix the gradient first")
    cv = pd.DataFrame([run(X, W, t, e, a, b) for r in range(2) for a, b in StratifiedKFold(5, shuffle=True, random_state=900 + r).split(X, e)])
    S = transfer_splits(X) | {"few drugs>many": (np.flatnonzero(X.CMCOUNT <= X.CMCOUNT.median()), np.flatnonzero(X.CMCOUNT > X.CMCOUNT.median()))}
    tr = pd.DataFrame({k: run(X, W, t, e, a, b) for k, (a, b) in S.items() if len(a) >= 150}).T
    f = lambda R, n: pd.DataFrame({n: R.mean(), n + " gain": R.sub(R["now"], axis=0).mean(), n + " wins": R.gt(R["now"], axis=0).mean()})
    print(f(cv, "cv").join(f(tr, "shift")).round(4).to_string())
