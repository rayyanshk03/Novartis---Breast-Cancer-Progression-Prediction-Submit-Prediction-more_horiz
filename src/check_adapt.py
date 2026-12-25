"""Do the adaptation steps help when the scored patients differ from the training patients?"""
import numpy as np, pandas as pd
from adapt import align, similarity
from data import load
from experiment import transfer_splits
from features import TRIAL, build
from metric import cindex
from models import PriorCox, rank01
from priors import PRIOR
from wide import COUNTS, WidePanel, build_wide, usable

d, T = load("data", "train"); X = build(d, T); W = build_wide(d, T); t, e = d.PROGRESSDAY.to_numpy(float), d.PROGRESS.to_numpy()
S = transfer_splits(X)
# more shifts a trial could show: fitter patients, first-line patients, more drugs written down
S |= {"ECOG0<ECOG1+": (np.flatnonzero(X.ecog_any == 1), np.flatnonzero(X.ecog_any == 0)),
      "advanced therapy>none": (np.flatnonzero(X.med_advanced == 1), np.flatnonzero(X.med_advanced == 0)),
      "few drugs>many": (np.flatnonzero(X.CMCOUNT <= X.CMCOUNT.median()), np.flatnonzero(X.CMCOUNT > X.CMCOUNT.median()))}
S = {k: v for k, v in S.items() if len(v[0]) >= 150}
rows = {}
for k, (a, b) in S.items():
    A, B, y, z = W.iloc[a], W.iloc[b], t[a], e[a]
    core = [c for c in usable(A) if not c.startswith(COUNTS)]
    w = similarity(A[core], B[core]); m = WidePanel(1).fit(A, y, z); mw = WidePanel(1).fit(A, y, z, w); BA = align(A, B)
    p = {"wide": m.predict(B), "wide aligned": m.predict(BA), "wide weighted": mw.predict(B), "wide both": mw.predict(BA)}
    p = {n: rank01(v) for n, v in p.items()}
    c = rank01(PriorCox(1., PRIOR).fit(X[TRIAL].iloc[a], y, z).predict(X[TRIAL].iloc[b]))
    p |= {"compact": c} | {f"wide+compact {s}": (1 - s) * p["wide"] + s * c for s in (.2, .35, .5)}
    rows[f"{k} ({len(a)}/{len(b)})"] = {n: cindex(t[b], e[b], v) for n, v in p.items()}
R = pd.DataFrame(rows).T
print(R.round(3).to_string()); g = R.sub(R["wide"], axis=0)
print(pd.DataFrame({"mean": R.mean(), "gain": g.mean(), "splits_won": (g > 0).mean()}).round(4).to_string())
