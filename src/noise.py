"""How far can one model's public score drift by luck alone?

Registry patients stand in for both halves, because the trial half has no labels.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from data import load
from features import CORE, build
from metric import cindex
from models import PriorCox, XGBCox, kernel, rank01
from priors import PRIOR

d, T = load("data", "train"); X = build(d, T)[CORE]
t, e = d.PROGRESSDAY.to_numpy(), d.PROGRESS.to_numpy()
N = {"public": (201, 121), "private": (373, 225)}   # 35% / 65% of ~574 registry and ~346 trial
rng = np.random.default_rng(0)
oof = np.zeros(len(X))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(X, e):
    ms = [PriorCox(.3, PRIOR), XGBCox(seeds=3, rounds=250, max_depth=2), kernel()]
    oof[va] = np.mean([rank01(m.fit(X.iloc[tr], t[tr], e[tr]).predict(X.iloc[va])) for m in ms], axis=0)
pub, prv = [], []
for _ in range(3000):
    i = rng.permutation(len(X)); s = []
    for n in (201, 121, 373, 225):
        s.append(cindex(t[i[:n]], e[i[:n]], oof[i[:n]])); i = i[n:]
    pub.append((s[0] + s[1]) / 2); prv.append((s[2] + s[3]) / 2)
pub, prv = np.array(pub), np.array(prv)
print("mean %.3f | public sd %.3f, middle 90%% %.3f to %.3f | private sd %.3f" % (pub.mean(), pub.std(), *np.quantile(pub, [.05, .95]), prv.std()))
print("public minus private sd %.3f" % (pub - prv).std())
