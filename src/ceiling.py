"""How strong must the signal be to reach a given score? Invented patients, no competition rows are read.

If log-hazard is normal with spread s, a model that knew every patient's true risk scores C(s).
Censoring and cohort sizes follow the shape of the task; `gap` is the hazard ratio between the
patient at the 90th percentile of risk and the one at the 10th.
"""
import numpy as np
from metric import cindex

rng = np.random.default_rng(0)


def perfect(s, n=1500, reps=12):
    out = []
    for _ in range(reps):
        eta = rng.normal(0, s, n); t = rng.exponential(np.exp(-eta)); c = rng.exponential(1.2, n) + .2
        out.append(cindex(np.minimum(t, c), (t <= c).astype(int), eta))
    return np.mean(out)


print("spread  score_if_risk_known_perfectly  hazard_ratio_p90_vs_p10")
for s in (.4, .6, .8, 1., 1.2, 1.5, 1.8, 2.2, 2.6):
    print(f"{s:>5}   {perfect(s):.3f}   {np.exp(2 * 1.2816 * s):.0f}x")
