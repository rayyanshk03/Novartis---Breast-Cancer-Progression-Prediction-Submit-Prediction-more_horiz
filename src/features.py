"""Patient-level features.

Two blocks are kept apart on purpose:
  clinical: things a doctor would call risk factors, defined the same way in both studies
  full:     clinical + counts + trajectories, for the registry half
Visit counts and missingness describe the study protocol rather than the patient, so
they are named `proto_*` and never used for the trial half.
"""
import numpy as np
import pandas as pd

VISITS = {
    "VS": ("VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT"]),
    "ECOG": ("ECOGDAY", ["ECOG"]),
    "ECG": ("ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]),
    "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
    "QS2": ("QSDAY", ["SCORE4", "SCORE5"]),
}


def _trajectory(df, day, cols, ids, name):
    out = {}
    df = df.sort_values(["USUBJID", day], kind="stable")
    out[f"proto_{name}_n"] = df.groupby("USUBJID")[day].nunique().reindex(ids).fillna(0)
    for c in cols:
        d = df[["USUBJID", day, c]].dropna()
        base = d[d[day] <= 7].groupby("USUBJID")[c].last().reindex(ids)
        post = d[d[day] > 7].groupby("USUBJID")[c]
        last = post.last().reindex(ids)
        out[f"{name}_{c}_base"] = base
        out[f"{name}_{c}_last"] = last.fillna(base)
        out[f"{name}_{c}_delta"] = last - base
        if c == "WEIGHT":
            out[f"{name}_WEIGHT_pct"] = (last - base) / base
    return out


def build(main, tabs):
    m = main.set_index("USUBJID")
    ids = m.index
    f = {}
    for name, (day, cols) in VISITS.items():
        f.update(_trajectory(tabs[name], day, cols, ids, name))
    h = tabs["VS"].groupby("USUBJID")["HEIGHT"].median().reindex(ids)
    f["bmi"] = f["VS_WEIGHT_last"] / (h / 100) ** 2

    f["age"] = m["AGEGROUP"]
    f["postmeno"] = (m["MENOSTAT"] == 2).astype(float).where(m["MENOSTAT"].notna())
    grade = m["HISTGRAD"].replace(99, np.nan)
    f["grade"] = grade
    f["g3"] = (grade >= 3).astype(float).where(grade.notna())
    f["stage_init"] = m["STAGEINIT"]
    f["denovo"] = (m["STAGEINIT"] == 8).astype(float).where(m["STAGEINIT"].notna())
    f["yrs_since_dx"] = np.log1p((-m["STAGEINITDAY"]).clip(lower=0) / 365.25)
    sites = [f"METALOC{i}" for i in range(1, 7)]
    for s in sites:
        f[s] = m[s]
    f["n_sites"] = m[sites].sum(axis=1)
    for c in ["META", "LOC", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "AEACNRIB",
              "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5"]:
        f[c] = m[c]

    med = tabs["PriorMED"]
    g = med.groupby("USUBJID")
    f["med_n"] = g.size().reindex(ids).fillna(0)
    f["med_advanced"] = med[med["PTMEDSET"] == 3].groupby("USUBJID").size().reindex(ids).notna().astype(float)
    f["med_progressed"] = med[(med["PTMEDREAS"] == 1) | (med["PTMEDBRESP"] == 4)].groupby(
        "USUBJID").size().reindex(ids).notna().astype(float)
    for k in range(1, 7):
        f[f"med_class{k}"] = med[med["PTMEDNAM"] == k].groupby("USUBJID").size().reindex(ids).notna().astype(float)
    # treatment-free interval: end of last adjuvant/neoadjuvant drug to baseline
    adj = med[med["PTMEDSET"].isin([1, 2]) & (med["PTMEDENDDAY"] <= 0)]
    tfi = -adj.groupby("USUBJID")["PTMEDENDDAY"].max().reindex(ids)
    f["tfi_yrs"] = np.log1p(tfi / 365.25)
    f["tfi_short"] = (tfi <= 365).astype(float)

    # Risk fades with time off treatment; patients with no earlier drug sit at 0.
    f["tfi_decay"] = np.exp(-tfi / (2 * 365.25)).fillna(0.0)
    f["adj_any"] = tfi.notna().astype(float)
    dur = (adj["PTMEDENDDAY"] - adj["PTMEDSTARTDAY"]).clip(lower=0).groupby(adj["USUBJID"]).sum().reindex(ids)
    f["adj_years"] = np.log1p(dur / 365.25).fillna(0.0)
    f["dx_decay"] = (np.exp(m["STAGEINITDAY"] / (5 * 365.25)) * (1 - f["denovo"])).fillna(0.0)
    f["ecog_worse"] = (f["ECOG_ECOG_delta"] > 0).astype(float)
    f["ecog_any"] = (f["ECOG_ECOG_last"] >= 1).astype(float).where(f["ECOG_ECOG_last"].notna())
    f["weight_loss"] = (-f["VS_WEIGHT_pct"]).clip(0, 0.15).fillna(0.0)
    # one quality-of-life number, each score turned so that higher = worse
    q = pd.DataFrame({c: sg * f[c] for c, sg in [("QS1_SCORE1_last", -1), ("QS1_SCORE2_last", -1),
                      ("QS1_SCORE3_last", 1), ("QS2_SCORE4_last", 1), ("QS2_SCORE5_last", -1)]})
    f["qol_bad"] = (q / 20).mean(axis=1)

    rad, sur = tabs["PriorRAD"], tabs["PriorSUR"]
    f["rad_n"] = rad.groupby("USUBJID").size().reindex(ids).fillna(0)
    f["rad_recent"] = rad[rad["RADIOSTARTDAY"] > -180].groupby("USUBJID").size().reindex(ids).notna().astype(float)
    f["rad_brain"] = rad[rad["RADIOLOC"] == 3].groupby("USUBJID").size().reindex(ids).notna().astype(float)
    f["sur_n"] = sur.groupby("USUBJID").size().reindex(ids).fillna(0)
    f["sur_residual"] = sur[sur["SURGERYRESIDIS"] == 1].groupby("USUBJID").size().reindex(ids).notna().astype(float)

    for c in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
        f[c] = np.log1p(m[c].fillna(0))
    counts = [c for c in m.columns if c.startswith(("SAESOC_", "CTCSOC_", "CTCHLG_", "MHSOC_", "CMATC_"))]
    X = pd.DataFrame(f, index=ids).astype(float)
    return pd.concat([X, np.log1p(m[counts].fillna(0).astype(float))], axis=1)


CLINICAL = ["age", "g3", "denovo", "yrs_since_dx", "n_sites",
            *[f"METALOC{i}" for i in range(1, 7)],
            "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
            "ECOG_ECOG_last", "QS1_SCORE1_last", "QS1_SCORE3_last", "VS_WEIGHT_pct",
            "med_advanced", "med_progressed", "tfi_short", "THERAPY1"]


# Compact set chosen on clinical grounds; continuous versions instead of cut-offs.
CORE = ["age", "grade", "denovo", "n_sites", "METALOC1", "METALOC2", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS2", "RECSTATUS3", "tfi_decay", "adj_any", "dx_decay", "med_progressed", "med_advanced",
        "med_n", "ecog_any", "ecog_worse", "qol_bad", "weight_loss", "THERAPY1", "CMCOUNT", "SAECOUNT"]


# Counts depend on how each study records things, so the trial half does without them.
TRIAL = [c for c in CORE if c not in ("CMCOUNT", "SAECOUNT", "med_n")]


def full_columns(X, min_nonzero=25):
    """Everything except protocol features and columns too rare to learn from."""
    return [c for c in X.columns if not c.startswith("proto_")
            and X[c].nunique() > 1 and (X[c].fillna(0) != 0).sum() >= min_nonzero]
