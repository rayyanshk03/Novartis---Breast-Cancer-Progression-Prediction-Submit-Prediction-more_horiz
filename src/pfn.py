"""SurvivalPFN: a transformer trained on made-up survival tables that reads our training patients as examples.

Model and weights: Shi-ang Qi, Vahid Balazadeh and collaborators, v0.1, Apache 2.0 (https://github.com/rgklab/SurvivalPFN,
arXiv 2605.15488). The idea of using it here, and of ranking by median and mean time, is AlekseiProvorov's (Apache 2.0 notebook).
Nothing in it was trained on patients. Its files are not in this repository: PFN_PATH says where they are.
Our inputs give masked codes no meaning.
"""
import hashlib, os, pathlib, sys
import numpy as np
from models import rank01

SHA = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
_loaded = {}


def windows_table(W, V):
    """Baseline facts plus each measurement at the start, near day 99, and the change between them."""
    keep = [c for c in V if c.startswith(("pt_", "med_", "rad_n", "sur_n", "log_"))] + ["early_relapse", "recent_or_failed", "WEIGHT_pct"]
    P = V[keep].copy()
    for m in ("ECOG", "SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5", "WEIGHT", "HRTRATE", "SYSBP"):
        for w in ("base", "late", "change"):
            P[f"{m}_{w}"] = W[f"{m}_{w}"]
    return P


def estimator():
    if not _loaded:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")                     # never contacts the internet
        root = pathlib.Path(os.environ.get("PFN_PATH", "/kaggle/input")); weights = next(root.rglob("survivalpfn_v0.1.pt"))
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == SHA, "not the published SurvivalPFN v0.1 file"
        sys.path.insert(0, str(next(root.rglob("survival_estimator.py")).parent.parent))
        from survivalpfn.survival_estimator import SurvivalEstimator
        _loaded.update(cls=SurvivalEstimator, path=str(weights))
    return _loaded["cls"](device="cpu", model_path=_loaded["path"])


class PFN:
    """orders: how many column orders to average, since the network is not blind to the order. blanks: leave gaps for the network to handle."""

    def __init__(self, orders=1, blanks=False):
        self.orders, self.blanks = orders, blanks

    def fit(self, X, t, e):
        import torch
        torch.manual_seed(0); self.use = [c for c in X if X[c].nunique() > 1]; self.med = X[self.use].median(); r = np.random.default_rng(0); self.m = []
        for k in range(self.orders):
            cols = list(self.use) if k == 0 else list(r.permutation(self.use))
            self.m.append((cols, estimator().fit(X=self._x(X, cols), T=np.maximum(np.asarray(t) - 99, 1).astype(np.float32), delta=np.asarray(e).astype(np.float32))))
        return self

    def _x(self, X, cols):
        return (X[cols] if self.blanks else X[cols].fillna(self.med[cols])).to_numpy(np.float32)

    def predict(self, X):
        out = []
        for cols, m in self.m:
            c = m.predict_event_distribution(self._x(X, cols)); out += [rank01(-c.median().numpy()), rank01(-c.rmst().numpy())]
        return np.mean(out, axis=0)
