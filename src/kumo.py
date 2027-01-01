"""Kumo Tabular: a transformer trained on made-up tables that reads our training patients as examples. Its weights are never changed.

Model and weights: NVIDIA, OpenMDW 1.1 (https://huggingface.co/nvidia/Kumo-Tabular); code: structured-data-models 0.4.0, Apache 2.0.
The idea of using it here, with one question per year, is Andrij's (aikhmelnytskyy, Apache 2.0 notebook). Nothing in it was trained on patients.
Its files are not in this repository: KUMO_PATH says where they are. Masked codes are plain numbers.
"""
import hashlib, importlib, os, pathlib, subprocess, sys
import numpy as np
import pandas as pd
from features import CORE, TRIAL, build
from freetime import time_table
from models import rank01
from varied import varied_table

SHA = "cc21484316949641cc3d65a7bb6c36cdea854cc569435755ff23b850018ec613"
WHEEL = "97f9422389a6dab2b26835a363d4f9630b05e7f599f07d40a08c0f9db017ef42"
HORIZONS = (365, 730, 1095)
_loaded = {}


def _is(path, sha): return hashlib.sha256(path.read_bytes()).hexdigest() == sha


def network(device=None):
    """The published classifier, read from disk. Never contacts the internet."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if device not in _loaded:
        os.environ["HF_HUB_OFFLINE"] = "1"; root = pathlib.Path(os.environ.get("KUMO_PATH", "/kaggle/input"))
        weights = next(p for p in root.rglob("classifier.pt") if _is(p, SHA)); code = next(root.rglob("sdm/__init__.py"), None)
        if code:
            sys.path.append(str(code.parent.parent))
        else:
            wheel = next(p for p in root.rglob("structured_data_models-*.whl") if _is(p, WHEEL)); subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", str(wheel)], check=True); importlib.invalidate_caches()
        import sdm
        m = sdm.models.KumoTabular(task="classification", size="large", pretrained=False, device="cpu"); (net,) = m.models.values()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        net.load_state_dict({k.replace(".sdpa.query_scaling.", ".query_scaling."): v for k, v in state.items()}, assign=True)
        _loaded[device] = sdm, m.to(device).eval()
    return (*_loaded[device], device)


def kumo_tables(main, tabs, W):
    """Three short tables of the same patients. The ranking is the mean over the three."""
    X = build(main, tabs)
    return {"few": X[list(dict.fromkeys([*CORE, *TRIAL]))], "compact": varied_table(W), "time": time_table(main, tabs)}


class Kumo:
    """Will she have progressed by one, two, three years? The mean of the three chances. Patients lost before a date are left out of its question."""

    def __init__(self, members=8, seed=0, device=None): self.members, self.seed, self.device = members, seed, device

    def fit(self, X, t, e):
        self.X = X.loc[:, X.nunique() > 1].astype(float); self.t, self.e = np.asarray(t, float), np.asarray(e, int); return self

    def predict(self, Q):
        import torch
        sdm, m, dev = network(self.device); Q = Q[self.X.columns].astype(float); out = []
        table = lambda d: sdm.TableTensor.from_pandas(df=d.reset_index(drop=True), stypes=kinds, device=dev)
        for h in HORIZONS:
            keep = (self.t > h) | (self.e == 1); y = ((self.t <= h) & (self.e == 1)).astype(int)[keep]
            if y.min() == y.max():
                continue
            D = self.X[keep].reset_index(drop=True).assign(target=np.where(y, "yes", "no")); kinds = {c: "numerical" for c in self.X} | {"target": "categorical"}; C = table(D)
            kinds = {c: "numerical" for c in self.X}; g = torch.Generator(device=dev).manual_seed(self.seed)
            with torch.no_grad(), torch.amp.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                p = m(x_context=C.drop_columns("target"), y_context=C[:, "target"], x_query=table(Q), num_estimators=self.members, generator=g)
            p = p.to_pandas() if hasattr(p, "to_pandas") else pd.DataFrame(p); out.append(p[[c for c in p if str(c).endswith("yes")][0]].to_numpy(float))
        return np.mean(out, axis=0)
