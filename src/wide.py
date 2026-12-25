"""Wide model for the trial half: every usable column, four very different learners, equal votes.

The design follows public Apache 2.0 notebooks that measured about 0.76 on the trial half:
  prvsiyan, "Breasts and Hope" (first version), and kalidenaiarys, "Clinical Cox domain ranks".
The code and the equal weights are ours. Masked columns stay numbered codes: features from those
notebooks that give a site or drug class a meaning are left out on purpose.
"""
import numpy as np
import pandas as pd
from models import PriorCox, ResidualModel, XGBCox, rank01

MEASURES = {"VS": ("VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT"]), "ECOG": ("ECOGDAY", ["ECOG"]),
            "ECG": ("ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]),
            "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"]), "QS2": ("QSDAY", ["SCORE4", "SCORE5"])}
COUNTS = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
CLINICAL_PARTS = ("pt_", "med_", "rad_", "sur_", "ECOG_", "SCORE")


def _curve(d, day, col):
    """First, last, extremes, mean, slope, baseline, late value and change of one measurement."""
    d = d[["USUBJID", day, col]].dropna().sort_values(["USUBJID", day], kind="stable")
    who, x, y = d["USUBJID"], d[day], d[col]
    out = d.groupby("USUBJID")[col].agg(["first", "last", "min", "max", "mean"])
    dx = x - x.groupby(who).transform("mean")
    var = (dx ** 2).groupby(who).sum()
    out["slope"] = 30 * (dx * y).groupby(who).sum() / var.where(var > 0)
    before, early = d[x <= 0].groupby("USUBJID")[col].last(), d[(x > 0) & (x <= 14)].groupby("USUBJID")[col].first()
    out["base"] = before.reindex(out.index).fillna(early.reindex(out.index))
    out["late"] = d[x >= 56].groupby("USUBJID")[col].last().reindex(out.index)
    out["change"] = out["late"] - out["base"]
    return out.add_prefix(f"{col}_")


def build_wide(main, tabs):
    m = main.set_index("USUBJID"); ids = m.index
    p = pd.DataFrame({c: m[c] for c in ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
                     *[f"METALOC{i}" for i in range(1, 7)], *[f"RECSTATUS{i}" for i in (1, 2, 3)],
                     *[f"THERAPY{i}" for i in range(1, 6)]]})
    p["grade"] = m["HISTGRAD"].replace(99, np.nan)
    p["denovo"] = (m["STAGEINIT"] == 8).astype(float).where(m["STAGEINIT"].notna())
    p["n_sites"] = m[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1, min_count=1)
    p["dx_days"] = -m["STAGEINITDAY"]; p["dx_log"] = np.log1p(p["dx_days"].clip(lower=0))
    for k in (1, 2):
        p[f"dose_action{k}"] = (m["AEACNRIB"] == k).astype(float)
    p["eth1"] = (m["ETHNIC"] == 1).astype(float) if "ETHNIC" in m else 0.0
    parts = [p.add_prefix("pt_"), m[["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]],
             m[[c for c in m if c.startswith(COUNTS)]].fillna(0)]

    for name, (day, cols) in MEASURES.items():
        d = tabs[name]
        if name == "VS":
            h = d.groupby("USUBJID")["HEIGHT"].median()
            d = d.assign(BMI=d["WEIGHT"] / (d["USUBJID"].map(h).astype(float) / 100) ** 2); cols = [*cols, "BMI"]
        parts += [_curve(d, day, c).reindex(ids) for c in cols]

    def block(d, prefix, start, end, codes):
        """Counts are 0 without a record; days since start and end stay blank."""
        g, f = d.groupby("USUBJID"), {}
        f["n"] = g.size().reindex(ids).fillna(0)
        f["since_end"], f["since_first"] = -g[end].max().reindex(ids), -g[start].min().reindex(ids)
        f["since_last_start"] = -g[start].max().reindex(ids)
        for c, ks in codes.items():
            for k in ks:
                f[f"{c}{k}"] = (d[c] == k).groupby(d["USUBJID"]).sum().reindex(ids).fillna(0) if c in d else pd.Series(0.0, ids)
        return pd.DataFrame(f).add_prefix(prefix)

    med = tabs["PriorMED"]
    parts += [block(med, "med_", "PTMEDSTARTDAY", "PTMEDENDDAY", {"PTMEDNAM": range(1, 7), "PTMEDSET": (1, 2, 3), "PTMEDREAS": (1,), "PTMEDBRESP": (4,)}),
              block(tabs["PriorRAD"], "rad_", "RADIOSTARTDAY", "RADIOENDDAY" if "RADIOENDDAY" in tabs["PriorRAD"] else "RADIOSTARTDAY",
                    {"RADIOLOC": range(1, 7), "RADIOSET": (1, 2, 3)}),
              block(tabs["PriorSUR"], "sur_", "SURGERYDAY", "SURGERYDAY", {"SURGERYRESIDIS": (1, 99)})]
    g = med.groupby("USUBJID")
    parts.append(pd.DataFrame({"med_classes": g["PTMEDNAM"].nunique().reindex(ids), "med_best": g["PTMEDBRESP"].min().reindex(ids),
                               "med_open": (med["PTMEDENDDAY"].isna() | (med["PTMEDENDDAY"] > 0)).groupby(med["USUBJID"]).sum().reindex(ids).fillna(0)}))
    X = pd.concat(parts, axis=1).astype(float)
    for c in ("WEIGHT_change",):
        X["WEIGHT_pct"] = 100 * X[c] / X["WEIGHT_base"]
    X["ECOG_worse"] = (X["ECOG_last"] > X["ECOG_first"]).astype(float).where(X["ECOG_last"].notna())
    return X.replace([np.inf, -np.inf], np.nan)


def usable(X, least=10):
    """Columns where at least `least` training patients differ from the commonest value."""
    return [c for c in X if X[c].nunique() > 1 and len(X) - X[c].fillna(0).value_counts().iloc[0] >= least]


class FlaggedCox(PriorCox):
    """Plain ridge Cox on clipped columns, with a flag for each column that is often blank."""

    def _frame(self, X):
        Z = X.clip(self.lo, self.hi, axis=1)
        return pd.concat([Z, X[self.flag].isna().astype(float).add_prefix("blank_")], axis=1)

    def fit(self, X, time, event, weight=None):
        self.lo, self.hi = X.quantile(.01), X.quantile(.99)
        self.flag = [c for c in X if X[c].isna().mean() > .05]
        return super().fit(self._frame(X), time, event, weight)

    def predict(self, X):
        return super().predict(self._frame(X))


class WidePanel:
    """Ridge Cox, boosting on everything, extra trees, and boosting on clinical columns; one vote each."""

    def __init__(self, seeds=4):
        self.seeds = seeds

    def fit(self, X, time, event, weight=None):
        from sklearn.ensemble import ExtraTreesRegressor
        use = usable(X); core = [c for c in use if not c.startswith(COUNTS)]
        clin = [c for c in core if c.startswith(CLINICAL_PARTS)]
        kw = dict(eta=.02, max_depth=2, subsample=.8, colsample_bytree=1, colsample_bynode=.5, min_child_weight=6, reg_lambda=6)
        self.m = [(core, FlaggedCox(2.0)), (use, XGBCox(self.seeds, 380, **kw)),
                  (core, ResidualModel(ExtraTreesRegressor(800, min_samples_leaf=18, max_features=.3, n_jobs=-1, random_state=0))),
                  (clin, XGBCox(self.seeds, 300, **kw))]
        for c, m in self.m:
            m.fit(X[c], time, event, weight)
        return self

    def members(self, X):
        return np.column_stack([rank01(m.predict(X[c])) for c, m in self.m])

    def predict(self, X):
        return self.members(X).mean(axis=1)
