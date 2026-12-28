"""Expected progression-free time up to one, two and three years after day 99, after AlekseiProvorov (Apache 2.0), as rewritten by the
public blend-weights notebook. Our code. It learns from patients who were still progression-free in a different way from our other models:
each patient gets a pseudo-observation (how much the group's expected time changes when they are left out), and plain regressors fit those.

Visits count in two windows only, day -45 to 14 and day 56 to 99, so that many visits and few visits mean the same thing.
Masked codes are plain numbers; all six drug classes are only counted.
"""
import numpy as np
import pandas as pd
from models import rank01
from varied import YEAR

EARLY, LATE = (-45, 14), (56, 99)
SCORES = (("QS1", "SCORE1", -.01, 1), ("QS1", "SCORE2", -.01, 1), ("QS1", "SCORE3", .01, 0), ("QS2", "SCORE4", .01, 0), ("QS2", "SCORE5", -.01, 1))


def _windows(t, day, value):
    d = t[["USUBJID", day]].assign(v=value).dropna()
    return [d[d[day].between(*w)].groupby("USUBJID")["v"].median() for w in (EARLY, LATE)]


def time_table(main, tabs):
    b = main.set_index("USUBJID"); ids = b.index; med = tabs["PriorMED"]; med = med[med["PTMEDSTARTDAY"] <= 0]
    sites = [f"METALOC{k}" for k in range(1, 7)]; among = lambda rows: pd.Series(ids.isin(rows).astype(float), index=ids)
    A = b[["AGEGROUP", "MENOSTAT", "META", "LOC", *sites, "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].astype(float)
    grade = b["HISTGRAD"].where(b["HISTGRAD"].between(1, 4)); A["grade_high"] = (grade >= 3).astype(float).where(grade.notna())
    A["denovo"] = (b["STAGEINIT"] == 8).astype(float).where(b["STAGEINIT"].notna()); A["sites"] = b[sites].sum(axis=1, min_count=1)
    A["since"] = np.log1p((-b["STAGEINITDAY"]).clip(lower=0) / YEAR); A["prior"] = among(med["USUBJID"])
    A["classes"] = med.groupby("USUBJID")["PTMEDNAM"].nunique().reindex(ids).fillna(0).astype(float)
    A["pd"] = among(med.loc[(med["PTMEDREAS"] == 1) | (med["PTMEDBRESP"] == 4), "USUBJID"])
    A["free"] = np.log1p(-med.loc[med["PTMEDENDDAY"] <= 0].groupby("USUBJID")["PTMEDENDDAY"].max() / YEAR).reindex(ids)
    e, l = _windows(tabs["ECOG"], "ECOGDAY", tabs["ECOG"]["ECOG"]); A["ECOG_base"], A["ECOG_last"] = e, l
    q = [_windows(tabs[t], "QSDAY", (tabs[t][c] * k + zero).clip(0, 1)) for t, c, k, zero in SCORES]     # 0 well, 1 ill
    B, L = (pd.DataFrame({i: w[j] for i, w in enumerate(q)}).reindex(ids) for j in (0, 1))
    A["burden_base"], A["burden_last"], A["burden_change"] = B.mean(axis=1), L.mean(axis=1), (L - B).mean(axis=1)
    e, l = _windows(tabs["VS"], "VSTESTDAY", tabs["VS"]["WEIGHT"]); A["weight_change"] = (l / e - 1)
    return A.astype(float).replace([np.inf, -np.inf], np.nan)


def physiology(main, tabs):
    """Early and late medians of vital signs and ECG, and the change between them."""
    vs, ecg = tabs["VS"], tabs["ECG"]; ok = vs["SYSBP"] > vs["DIABP"]; ids = main["USUBJID"]
    beat = lambda s: s.where(s.between(35, 180))
    rate, rr = beat(ecg["EGHEARTRAT"]), ecg["RRINTERV"].where(ecg["RRINTERV"].between(330, 1800))
    rr = rr.where((60000 / rr - rate).abs().le(15) | rate.isna(), 60000 / rate).fillna(60000 / rate)
    qtc = ecg["QTINTERV"].where(ecg["QTINTERV"].between(250, 600)) / (rr / 1000) ** (1 / 3)
    qtc = qtc.where(qtc.between(280, 650)).fillna(ecg["QTCFTIME"].where(ecg["QTCFTIME"].between(280, 650)))
    both = pd.concat([pd.DataFrame({"USUBJID": vs["USUBJID"], "day": vs["VSTESTDAY"], "rate": beat(vs["HRTRATE"])}), pd.DataFrame({"USUBJID": ecg["USUBJID"], "day": ecg["ECGDAY"], "rate": rate})])
    parts = {"pulse": (vs, "VSTESTDAY", (vs["SYSBP"] - vs["DIABP"]).where(ok)), "arterial": (vs, "VSTESTDAY", ((vs["SYSBP"] + 2 * vs["DIABP"]) / 3).where(ok)),
             "shock": (vs, "VSTESTDAY", (vs["HRTRATE"] / vs["SYSBP"]).where(ok)), "bmi": (vs, "VSTESTDAY", vs["WEIGHT"] / (vs["HEIGHT"].where(vs["HEIGHT"].between(125, 215)) / 100) ** 2),
             "qtc": (ecg, "ECGDAY", qtc), "rate": (both, "day", both["rate"].to_numpy())}
    out = pd.DataFrame(index=pd.Index(ids, name="USUBJID"))
    for k, (t, day, v) in parts.items():
        e, l = _windows(t, day, v); out[k + "_early"], out[k + "_late"] = e, l; out[k + "_change"] = out[k + "_late"] - out[k + "_early"]
    return out.astype(float).replace([np.inf, -np.inf], np.nan)


def _area(when, events, risk, h):
    """Expected time without progression up to h, from the counts at each progression time (one row per patient left out)."""
    k = np.searchsorted(when, h); S = np.cumprod(1 - events[:, :k] / np.maximum(risk[:, :k], 1), axis=1)
    return np.c_[np.ones(len(S)), S] @ np.diff(np.r_[0., when[:k], h])


def pseudo_times(t, e, horizons=(365., 730., 1095.)):
    """Jackknife pseudo-observations of progression-free time up to each horizon, counted from day 99, as a share of the horizon."""
    s, e = np.maximum(np.asarray(t, float) - 99, 0), np.asarray(e, bool); n = len(s); when = np.unique(s[e])
    here, fails = (s[:, None] >= when).astype(float), ((s[:, None] == when) & e[:, None]).astype(float); risk, events = here.sum(0)[None], fails.sum(0)[None]
    return [(n * _area(when, events, risk, h) - (n - 1) * _area(when, events - fails, risk - here, h)) / h for h in horizons]


class FreeTime:
    """Ridge, extra trees, boosted trees and a support vector machine on three horizons, averaged as ranks. High means high risk."""

    def _z(self, X): return ((X[self.mu.index].clip(self.lo, self.hi, axis=1).fillna(self.med) - self.mu) / self.sd).fillna(0).to_numpy()

    def fit(self, X, t, e):
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.svm import SVR
        X = X.loc[:, (X.nunique() > 1) & (X.notna().mean() >= .15)]; self.lo, self.hi, self.med = X.quantile(.01), X.quantile(.99), X.median()
        C = X.clip(self.lo, self.hi, axis=1).fillna(self.med); self.mu, self.sd = C.mean(), C.std().replace(0, 1); Z = self._z(X); self.m = []
        for j, y in enumerate(pseudo_times(t, e)):
            self.m += [Ridge(alpha=25.).fit(Z, y), ExtraTreesRegressor(160, min_samples_leaf=10, max_features=.7, random_state=19 + j, n_jobs=-1).fit(Z, y),
                       HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=7, min_samples_leaf=25, learning_rate=.04, l2_regularization=7., random_state=19 + j).fit(Z, y),
                       SVR(C=.35, epsilon=.12).fit(Z, y)]
        return self

    def predict(self, X):
        Z = self._z(X); return np.mean([rank01(-m.predict(Z)) for m in self.m], axis=0)
