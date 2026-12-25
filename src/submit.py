"""Train on train.csv, score whatever test set is present, write submission.csv."""
import argparse
import numpy as np
import pandas as pd
from data import load
from features import CLINICAL, build, full_columns
from models import PriorCox, XGBCox, rank01
from priors import PRIOR


def predict(root):
    tr, trt = load(root, "train"); te, tet = load(root, "test")
    X, Z = build(tr, trt), build(te, tet)
    t, e = tr["PROGRESSDAY"], tr["PROGRESS"]
    full = full_columns(X)
    Z = Z.reindex(columns=X.columns)
    clin = PriorCox(0.1, PRIOR).fit(X[CLINICAL], t, e).predict(Z[CLINICAL])
    ridge = PriorCox(1.0).fit(X[full], t, e).predict(Z[full])
    trees = XGBCox().fit(X[full], t, e).predict(Z[full])
    study = te["STUDYTYPE"].to_numpy()
    out = np.zeros(len(te))
    for s in np.unique(study):
        i = study == s
        # The metric ranks within each study, so each study gets its own recipe.
        out[i] = rank01(clin[i]) if s == 1 else np.mean([rank01(p[i]) for p in (clin, ridge, trees)], axis=0)
    return pd.DataFrame({"USUBJID": te["USUBJID"], "prediction": out})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--out", default="submission.csv")
    a = a.parse_args()
    s = predict(a.data)
    assert np.isfinite(s["prediction"]).all() and s["USUBJID"].is_unique
    s.to_csv(a.out, index=False); print("wrote", a.out, len(s), "rows")
