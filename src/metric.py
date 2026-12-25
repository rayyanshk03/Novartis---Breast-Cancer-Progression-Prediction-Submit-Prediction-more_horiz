"""Domain-stratified Harrell C-index, as defined on the competition page."""
import numpy as np


def cindex(time, event, risk):
    """Higher risk = earlier progression. Same pair rules as lifelines."""
    t = np.asarray(time, float)
    e = np.asarray(event).astype(bool)
    r = np.asarray(risk, float)
    ti, ri = t[e][:, None], r[e][:, None]
    ok = (ti < t[None]) | ((ti == t[None]) & ~e[None])
    n = ok.sum()
    if n == 0:
        return np.nan
    return float((((ri > r[None]) & ok).sum() + 0.5 * ((ri == r[None]) & ok).sum()) / n)


def stratified_cindex(time, event, risk, study):
    time, event, risk, study = map(np.asarray, (time, event, risk, study))
    return float(np.mean([cindex(time[study == s], event[study == s], risk[study == s])
                          for s in np.unique(study)]))
