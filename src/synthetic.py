"""Invented data with the documented schema, to test code without the real files."""
from pathlib import Path
import numpy as np
import pandas as pd


def make(root, split, n, study, seed):
    r = np.random.default_rng(seed)
    root = Path(root); (root / split).mkdir(parents=True, exist_ok=True)
    ids = np.array([f"{seed:04x}{i:012x}" for i in range(n)])
    m = pd.DataFrame({"USUBJID": ids, "STUDYTYPE": study})
    m["AGEGROUP"] = r.integers(1, 6, n); m["MENOSTAT"] = r.integers(1, 3, n)
    m["STAGEINIT"] = r.choice([1, 3, 5, 8, np.nan], n); m["STAGEBSL"] = 8
    m["STAGEINITDAY"] = -r.integers(1, 5000, n); m["HISTGRAD"] = r.choice([1, 2, 3, 99], n)
    for c in ["META", "LOC", *[f"METALOC{i}" for i in range(1, 7)], *[f"RECSTATUS{i}" for i in (1, 2, 3)]]:
        m[c] = r.integers(0, 2, n)
    for i in range(1, 6):
        m[f"THERAPY{i}"] = r.integers(0, 2, n) * (i < 5 or study == 1)
    m["AEACNRIB"] = r.choice([1, 2, np.nan], n)
    for c in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
        m[c] = r.poisson(1, n)
    for p, k in [("SAESOC_", 17), ("CTCSOC_", 17), ("MHSOC_", 24), ("CMATC_", 70)]:
        m = pd.concat([m, pd.DataFrame(r.poisson(.2, (n, k)), columns=[f"{p}{i+1}" for i in range(k)])], axis=1)
    risk = .7 * m["METALOC1"] + .4 * (m["HISTGRAD"] == 3) - .1 * m["AGEGROUP"]
    if split == "train":
        t = 100 + r.exponential(900 * np.exp(-risk)); c = 100 + r.uniform(50, 1800, n)
        m["PROGRESS"] = (t <= c).astype(int); m["PROGRESSDAY"] = np.ceil(np.minimum(t, c))
    m.to_csv(root / f"{split}.csv", index=False)

    def long(day, cols, k):
        w = r.choice(ids, n * k)
        d = pd.DataFrame({"USUBJID": w, day: r.integers(-20, 100, n * k)})
        for c, (a, b) in cols.items():
            d[c] = r.normal(a, b, n * k)
        return d
    T = {"VS": long("VSTESTDAY", dict(HRTRATE=(75, 9), DIABP=(78, 8), SYSBP=(130, 12), WEIGHT=(70, 11), HEIGHT=(164, 6)), 3),
         "ECG": long("ECGDAY", dict(QTCFTIME=(420, 20), QTINTERV=(390, 25), RRINTERV=(800, 90), EGHEARTRAT=(75, 9)), 2),
         "QS1": long("QSDAY", dict(SCORE1=(60, 15), SCORE2=(70, 15), SCORE3=(25, 10)), 1),
         "QS2": long("QSDAY", dict(SCORE4=(20, 10), SCORE5=(70, 10)), 1),
         "ECOG": long("ECOGDAY", {}, 2), "PriorMED": long("PTMEDSTARTDAY", {}, 1),
         "PriorRAD": long("RADIOSTARTDAY", {}, 1), "PriorSUR": long("SURGERYDAY", {}, 1)}
    q = len(T["PriorMED"])
    T["ECOG"]["ECOG"] = r.integers(0, 3, len(T["ECOG"]))
    T["PriorMED"] = T["PriorMED"].assign(PTMEDNAM=r.integers(1, 7, q), PTMEDENDDAY=-r.integers(0, 3000, q),
        PTMEDSET=r.integers(1, 4, q), PTMEDBRESP=r.integers(1, 5, q), PTMEDREAS=r.integers(1, 3, q))
    T["PriorRAD"]["RADIOLOC"] = r.integers(1, 7, q); T["PriorSUR"]["SURGERYRESIDIS"] = r.integers(0, 2, q)
    for k, d in T.items():
        d.to_csv(root / split / f"{k}.csv", index=False)
