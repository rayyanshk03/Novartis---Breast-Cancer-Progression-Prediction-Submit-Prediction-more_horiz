"""Registry model after goodpjw2008 ("Two-study survival blend", Apache 2.0), as rewritten by the public blend-weights notebook.

A small table on disease and earlier treatment, where each treatment fades as exp(-years), then "progressed before day h?" classifiers
and a straight line fitted on pairs of patients. Our code, with one change: the original singles out one masked drug class. Here all six
classes are treated alike, as numbers.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from models import rank01
from varied import YEAR, ByDay, Together

MEASURED = 14            # the last 14 columns summarise the visit tables


def _daily(t, day, value):
    """One reading per day from day -365 on: mean, last, max, the one nearest day 0 (up to day 14) and the change after it."""
    d = t.loc[t[day] >= -365, ["USUBJID", day, value]].groupby(["USUBJID", day])[value].median().dropna().reset_index()
    g = d.groupby("USUBJID")[value]; out = g.agg(["mean", "last", "max"])
    near = d[d[day] <= 14].assign(far=lambda z: z[day].abs()).sort_values(["USUBJID", "far", day])
    out["base"] = near.groupby("USUBJID")[value].first(); out["change"] = d[d[day] > 14].groupby("USUBJID")[value].last() - out["base"]
    return out


def recency_table(main, tabs):
    b = main.set_index("USUBJID"); ids = b.index; med, rad, sur = tabs["PriorMED"], tabs["PriorRAD"], tabs["PriorSUR"]
    fade = lambda day: np.exp(-(-day).clip(lower=0) / YEAR).reindex(ids).fillna(0)
    newest = lambda t, day: t.groupby("USUBJID")[day].max()
    count = lambda rows: rows.groupby(med["USUBJID"]).sum().reindex(ids).fillna(0).astype(float)
    end, start, stopped = med["PTMEDENDDAY"], med["PTMEDSTARTDAY"], med["PTMEDREAS"] == 1
    sites = [f"METALOC{k}" for k in range(1, 7)]; back = b["STAGEINIT"] != 8
    A = pd.DataFrame({"age": b["AGEGROUP"], "premeno": (b["MENOSTAT"] == 1).astype(float), "denovo": (~back).astype(float), "since": np.log1p((-b["STAGEINITDAY"]).clip(lower=0)),
                      "meta": b["META"], "loc": b["LOC"]})
    A[sites] = b[sites]; A["sites"] = b[sites].sum(axis=1, min_count=1)
    for c in ("RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "THERAPY1", "THERAPY3"):
        A[c] = b[c]
    A["grade"] = b["HISTGRAD"].where(b["HISTGRAD"].between(1, 4))
    A["lines"], A["stopped_pd"], A["best_pd"], A["advanced"] = count(med["USUBJID"].notna()), count(stopped), count(med["PTMEDBRESP"] == 4), count(med["PTMEDSET"] == 3)
    A["f_end"], A["f_start"], A["f_first"] = fade(newest(med, "PTMEDENDDAY").fillna(newest(med, "PTMEDSTARTDAY"))), fade(newest(med, "PTMEDSTARTDAY")), fade(med.groupby("USUBJID")["PTMEDSTARTDAY"].min())
    A["f_rad"], A["f_sur"], A["f_relapse"] = fade(newest(rad, "RADIOENDDAY" if "RADIOENDDAY" in rad else "RADIOSTARTDAY")), fade(newest(sur, "SURGERYDAY")), fade(b["STAGEINITDAY"].where(back))
    for name, rows in [("f_pd", stopped), ("f_adjuvant", med["PTMEDSET"] == 1), *[(f"f_class{k}", med["PTMEDNAM"] == k) for k in range(1, 7)]]:
        A[name] = fade(newest(med[rows], "PTMEDENDDAY"))
    ecog = _daily(tabs["ECOG"], "ECOGDAY", "ECOG").reindex(ids); A["ecog"], A["ecog_last"], A["ecog_max"] = ecog["base"], ecog["last"], ecog["max"]
    has = lambda rows: (count(rows) > 0).astype(float)
    A["within_1y"], A["within_6m"], A["pd_1y"], A["adv"] = has((end > -365) | end.isna()), has((end > -183) | end.isna()), has(stopped & (end > -365)), has(med["PTMEDSET"] == 3)
    A["adv_or_pd"] = A[["adv", "pd_1y"]].max(axis=1)
    vs, ecg = tabs["VS"], tabs["ECG"]; tall = vs["HEIGHT"].where(vs["HEIGHT"].between(130, 210)).groupby(vs["USUBJID"]).median()
    vs = vs.assign(PULSE=vs["SYSBP"] - vs["DIABP"], BMI=vs["WEIGHT"] / (vs["USUBJID"].map(tall).astype(float) / 100) ** 2)
    ecg = ecg.assign(QTCFTIME=ecg["QTCFTIME"].clip(300, 650), RRINTERV=ecg["RRINTERV"].clip(300, 1600)); kg = _daily(vs, "VSTESTDAY", "WEIGHT"); M = {}
    for v in ("PULSE", "SYSBP", "HRTRATE", "BMI"):
        M["mean_" + v] = _daily(vs, "VSTESTDAY", v)["mean"]
    M["weight_change"] = 100 * kg["change"] / kg["base"]
    M["mean_RR"], M["mean_QTCF"], M["change_QT"] = _daily(ecg, "ECGDAY", "RRINTERV")["mean"], _daily(ecg, "ECGDAY", "QTCFTIME")["mean"], _daily(ecg, "ECGDAY", "QTINTERV")["change"]
    for t, k in (("QS1", 1), ("QS1", 2), ("QS1", 3), ("QS2", 4), ("QS2", 5)):
        M[f"mean_SCORE{k}"] = _daily(tabs[t], "QSDAY", f"SCORE{k}")["mean"]
    M["mean_ECOG"] = ecog["mean"]
    assert len(M) == MEASURED
    return A.join(pd.DataFrame(M).reindex(ids)).astype(float).replace([np.inf, -np.inf], np.nan)


class LinePairs:
    """A straight line fitted on "who progressed first?", on a random part of the pairs."""

    def __init__(self, lam=.5, most=400_000): self.lam, self.most = lam, most

    def _z(self, X): return ((X[self.mu.index].clip(self.lo, self.hi, axis=1) - self.mu) / self.sd).fillna(0).to_numpy()

    def fit(self, X, t, e):
        t, e = np.asarray(t, float), np.asarray(e); X = X.loc[:, X.nunique() > 1]; self.lo, self.hi = X.quantile(.01), X.quantile(.99); C = X.clip(self.lo, self.hi, axis=1)
        self.mu, self.sd = C.mean(), C.std().replace(0, 1); Z = self._z(X); n = len(t)
        i, j = np.nonzero((e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0))))
        if len(i) > self.most:
            k = np.random.default_rng(0).choice(len(i), self.most, replace=False); i, j = i[k], j[k]

        def loss(b):
            s = Z @ b; d = s[j] - s[i]; q = 1 / (1 + np.exp(-d.clip(-30, 30))) / len(i)
            return np.logaddexp(0, d).mean() + .5 * self.lam * b @ b, Z.T @ (np.bincount(j, q, n) - np.bincount(i, q, n)) + self.lam * b
        self.b = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, X): return self._z(X) @ self.b


class Filled:
    """Training medians for blanks, on all columns or on the ones before the visit summaries."""

    def __init__(self, inner, facts=False): self.inner, self.facts = inner, facts

    def _x(self, X): return (X.iloc[:, :-MEASURED] if self.facts else X).fillna(self.med)

    def fit(self, X, t, e): self.med = X.median().fillna(0); self.inner.fit(self._x(X), t, e); return self

    def predict(self, X): return self.inner.predict(self._x(X))


def study_model(seeds=3):
    return Together(Filled(ByDay(seeds=seeds), facts=True), Filled(ByDay(seeds=seeds)), Filled(LinePairs(), facts=True))
