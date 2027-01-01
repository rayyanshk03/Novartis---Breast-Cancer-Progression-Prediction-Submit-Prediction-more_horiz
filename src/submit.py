"""Train on train.csv, score whatever test set is present, write submission.csv."""
import argparse
import numpy as np
import pandas as pd
from adapt import relearn, similarity
from curves import with_curves
from data import load
from features import CORE, TRIAL, build
from freetime import FreeTime, time_table
from kumo import Kumo, kumo_tables
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR
from recency import recency_table, study_model
from varied import FAMILIES, Together, varied_table
from wide import COUNTS, WidePanel, build_wide, usable

# One switch changes per submission, so a score change has one cause.
REGISTRY_WIDE = 0.50     # wide panel's share for registry patients; the compact blend has the rest
TRIAL_WIDE = 0.65        # wide panel's share for trial patients; the compact Cox has the rest
TRIAL_WEIGHTED = False   # favour training patients who resemble the trial patients
TRIAL_RELEARN = 0.0      # share of the ranking relearned on the trial patients themselves
REGISTRY_CURVES = "raw"  # repeated measurements in the wide panel: raw, shrunk or none
TRIAL_CURVES = "raw"
REGISTRY_VARIED = 0.0    # share of the five different kinds of model in varied.py
TRIAL_VARIED = 0.0
REGISTRY_RECENCY = 0.0   # share of the recency model, mixed in after the others
TRIAL_RECENCY = 0.0
TRIAL_FREETIME = 0.0     # share of the progression-free time model, mixed in before relearning
REGISTRY_KUMO = 0.0      # share of NVIDIA's pretrained Kumo Tabular, which reads the training patients as examples
TRIAL_KUMO = 0.0


def predict(root):
    tr, trt = load(root, "train"); te, tet = load(root, "test")
    X, Z = build(tr, trt), build(te, tet)
    W = build_wide(tr, trt); V = build_wide(te, tet).reindex(columns=W.columns)
    t, e = tr["PROGRESSDAY"], tr["PROGRESS"]
    fitted = {}                      # one wide panel per way of using the repeated measurements

    def wide(kind):
        if kind not in fitted:
            A, B = with_curves(kind, W, V, (tr, trt), (te, tet)); fitted[kind] = WidePanel().fit(A, t, e), B
        return fitted[kind]
    if REGISTRY_VARIED or TRIAL_VARIED:
        P, Q = varied_table(W), varied_table(V); varied = Together(*[f() for f in FAMILIES.values()]).fit(P, t, e)
    if REGISTRY_RECENCY or TRIAL_RECENCY:
        P2, Q2 = recency_table(tr, trt), recency_table(te, tet); recency = study_model().fit(P2, t, e)
    if REGISTRY_KUMO or TRIAL_KUMO:
        P3, Q3 = kumo_tables(tr, trt, W), kumo_tables(te, tet, V)
    study = te["STUDYTYPE"].to_numpy(); out = np.zeros(len(te))
    for s in np.unique(study):       # the metric ranks within each study, so each gets its own recipe
        i = study == s
        if s == 1:
            m, B = wide(TRIAL_CURVES)
            if TRIAL_WEIGHTED and i.sum() >= 50:      # the six placeholder rows are too few to compare with
                core = [c for c in usable(W) if not c.startswith(COUNTS)]
                m, B = WidePanel().fit(W, t, e, similarity(W[core], V.loc[i, core])), V
            compact, share = PriorCox(1.0, PRIOR).fit(X[TRIAL], t, e).predict(Z.loc[i, TRIAL]), TRIAL_WIDE
        else:
            ms = (PriorCox(0.3, PRIOR), XGBCox(rounds=250, max_depth=2), kernel())
            compact = np.mean([rank01(k.fit(X[CORE], t, e).predict(Z.loc[i, CORE])) for k in ms], axis=0)
            (m, B), share = wide(REGISTRY_CURVES), REGISTRY_WIDE
        out[i] = share * rank01(m.predict(B[i])) + (1 - share) * rank01(compact)
        mix = TRIAL_VARIED if s == 1 else REGISTRY_VARIED
        if mix:
            out[i] = (1 - mix) * rank01(out[i]) + mix * rank01(varied.predict(Q[i]))
        mix = TRIAL_RECENCY if s == 1 else REGISTRY_RECENCY
        if mix:
            out[i] = (1 - mix) * rank01(out[i]) + mix * rank01(recency.predict(Q2[i]))
        if s == 1 and TRIAL_FREETIME:
            free = FreeTime().fit(time_table(tr, trt), t, e).predict(time_table(te, tet)[i])
            out[i] = (1 - TRIAL_FREETIME) * rank01(out[i]) + TRIAL_FREETIME * rank01(free)
        mix = TRIAL_KUMO if s == 1 else REGISTRY_KUMO
        if mix:
            kumo = np.mean([rank01(Kumo().fit(P3[k], t, e).predict(Q3[k][i])) for k in P3], axis=0)
            out[i] = (1 - mix) * rank01(out[i]) + mix * rank01(kumo)
        if s == 1 and TRIAL_RELEARN and i.sum() >= 50:
            now = rank01(out[i])
            out[i] = (1 - TRIAL_RELEARN) * now + TRIAL_RELEARN * rank01(relearn(V[i], now))
    return pd.DataFrame({"USUBJID": te["USUBJID"], "prediction": out})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--out", default="submission.csv")
    a = a.parse_args()
    s = predict(a.data)
    assert np.isfinite(s["prediction"]).all() and s["USUBJID"].is_unique
    s.to_csv(a.out, index=False); print("wrote", a.out, len(s), "rows")
