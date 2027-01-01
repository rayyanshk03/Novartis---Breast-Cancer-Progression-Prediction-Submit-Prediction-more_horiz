import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import submit
from adapt import relearn
from data import load
from features import build
from metric import cindex
from models import PriorCox, _cox_loss
from submit import predict
from synthetic import make
from wide import build_wide


def test_metric_matches_lifelines():
    r = np.random.default_rng(0)
    for _ in range(20):
        t, e, p = r.integers(100, 160, 80), r.integers(0, 2, 80), r.integers(0, 15, 80)
        assert cindex(t, e, p) == pytest.approx(concordance_index(t, -p, e))


def test_cox_matches_lifelines_and_gradient():
    r = np.random.default_rng(1)
    X = pd.DataFrame(r.normal(size=(400, 3)), columns=list("abc"))
    t = r.exponential(np.exp(-X["a"] + .5 * X["b"])); e = r.integers(0, 2, 400)
    m = PriorCox(1e-8).fit(X, t, e)
    ref = CoxPHFitter().fit(X.assign(t=t, e=e), "t", "e").params_
    assert np.allclose(m.beta / m.sd, ref, atol=2e-2)
    o = np.argsort(-t); Z, ee, end = X.to_numpy()[o], e[o].astype(float), np.arange(400)
    b = np.array([.1, -.2, .3]); f = lambda b: _cox_loss(b, Z, end, ee, np.zeros(3), .1)
    num = [(f(b + h)[0] - f(b - h)[0]) / 2e-5 for h in np.eye(3) * 1e-5]
    assert np.allclose(num, f(b)[1], atol=1e-6)


def test_strong_penalty_returns_prior():
    r = np.random.default_rng(2)
    X = pd.DataFrame(r.normal(size=(200, 2)), columns=["a", "b"])
    m = PriorCox(1e6, {"a": .7}).fit(X, r.exponential(size=200), np.ones(200))
    assert np.allclose(m.beta / m.sd, [.7, 0], atol=1e-3)


def test_end_to_end_with_empty_tables(tmp_path):
    make(tmp_path, "train", 300, 2, 1); make(tmp_path, "test", 40, 1, 2)
    d = pd.read_csv(tmp_path / "test.csv"); d.loc[:19, "STUDYTYPE"] = 2; d.to_csv(tmp_path / "test.csv", index=False)
    for t in ("PriorMED", "QS1", "ECG"):       # a patient or a whole table may have no rows
        p = tmp_path / "test" / f"{t}.csv"; pd.read_csv(p).iloc[:0].to_csv(p, index=False)
    s = predict(tmp_path)
    assert len(s) == 40 and np.isfinite(s["prediction"]).all() and s["USUBJID"].is_unique


def test_features_do_not_depend_on_other_patients(tmp_path):
    make(tmp_path, "train", 60, 2, 3)
    m, T = load(tmp_path, "train"); a = build(m, T)
    keep = m["USUBJID"][:20]
    b = build(m[:20], {k: v[v["USUBJID"].isin(keep)] for k, v in T.items()})
    pd.testing.assert_frame_equal(a.iloc[:20], b)
    small = {k: v[v["USUBJID"].isin(keep)] for k, v in T.items()}
    pd.testing.assert_frame_equal(build_wide(m, T).iloc[:20], build_wide(m[:20], small))


def test_curve_numbers_by_hand():
    from wide import _curve
    d = pd.DataFrame({"USUBJID": "a", "day": [-5, 0, 30, 60, 90], "v": [9., 1, 2, 3, 4]})
    r = _curve(d.iloc[1:], "day", "v").loc["a"]
    assert (r["v_base"], r["v_late"], r["v_change"], r["v_max"]) == (1, 4, 3, 4) and r["v_slope"] == pytest.approx(1)


def test_every_model_uses_the_published_risks():
    from features import CORE, TRIAL
    from priors import PRIOR
    need = {"age", "n_sites", "med_advanced", "grade", "ecog_any", "tfi_decay"}
    assert need <= set(PRIOR) and need <= set(CORE) and need <= set(TRIAL)


def test_relearn_ignores_units_and_blanks_and_finds_the_signal():
    r = np.random.default_rng(4); Z = pd.DataFrame(r.normal(size=(300, 5)), columns=list("abcde")); y = Z["a"] + r.normal(size=300)
    Z["empty"] = np.nan; Z["rare"] = (np.arange(300) < 3).astype(float); Z.loc[::7, "b"] = np.nan
    p = relearn(Z, y)
    assert np.isfinite(p).all() and np.corrcoef(p, Z["a"])[0, 1] > .9
    assert np.allclose(p, relearn(Z.assign(a=Z["a"] * 40 + 9), y))
    assert np.allclose(p, relearn(Z.drop(columns=["empty", "rare"]), y))


def test_relearning_changes_trial_patients_only(tmp_path, monkeypatch):
    make(tmp_path, "train", 200, 2, 5); make(tmp_path, "test", 160, 1, 6)
    d = pd.read_csv(tmp_path / "test.csv"); d.loc[:79, "STUDYTYPE"] = 2; d.to_csv(tmp_path / "test.csv", index=False)
    a = predict(tmp_path); monkeypatch.setattr(submit, "TRIAL_RELEARN", .3); b = predict(tmp_path)
    same = np.isclose(a["prediction"], b["prediction"])
    assert same[:80].all() and not same[80:].all()


def test_shrunk_lines_beat_least_squares_and_ignore_other_patients():
    from curves import shrink
    r = np.random.default_rng(7); b = np.c_[70 + 8 * r.normal(size=600), -.3 + .5 * r.normal(size=600)]; S = []
    for a0, a1 in b:
        x = r.uniform(0, 3.3, r.integers(2, 7)); y = a0 + a1 * x + 1.5 * r.normal(size=len(x))
        S.append([len(x), x.sum(), (x * x).sum(), y.sum(), (x * y).sum(), (y * y).sum()])
    S = {"q": np.array(S)}; F = shrink(S, S); n, x, xx, y, xy, _ = S["q"].T; ols = (n * xy - x * y) / (n * xx - x * x)
    rmse = lambda v: np.sqrt(np.mean((v - b[:, 1]) ** 2))
    assert rmse(F["q_eb_slope"]) < min(rmse(ols), .5) and abs(F["q_eb_slope"].mean() + .3) < .1
    assert np.allclose(F.iloc[:20], shrink(S, {"q": S["q"][:20]}))
    assert shrink(S, {"q": np.zeros((3, 6))}).isna().all().all()


def test_curve_switches_change_only_their_own_half(tmp_path, monkeypatch):
    make(tmp_path, "train", 200, 2, 5); make(tmp_path, "test", 80, 1, 6)
    d = pd.read_csv(tmp_path / "test.csv"); d.loc[:39, "STUDYTYPE"] = 2; d.to_csv(tmp_path / "test.csv", index=False)
    a = predict(tmp_path)["prediction"]
    for name, kind, mine in [("TRIAL_CURVES", "shrunk", slice(40, 80)), ("REGISTRY_CURVES", "none", slice(0, 40)),
                             ("TRIAL_VARIED", .5, slice(40, 80)), ("REGISTRY_VARIED", .5, slice(0, 40)),
                             ("TRIAL_RECENCY", .5, slice(40, 80)), ("REGISTRY_RECENCY", .5, slice(0, 40))]:
        with monkeypatch.context() as m:
            m.setattr(submit, name, kind); b = predict(tmp_path)["prediction"]
        moved = ~np.isclose(a, b); assert moved[mine].any() and moved.sum() == moved[mine].sum() and np.isfinite(b).all()


def test_every_kind_of_model_ranks_early_progression_first():
    from metric import cindex
    from varied import FAMILIES
    r = np.random.default_rng(3); X = pd.DataFrame(r.normal(size=(500, 6)), columns=list("abcdef")); X["blank"] = np.nan; X.loc[::9, "b"] = np.nan
    t = 100 + 600 * r.exponential(size=500) * np.exp(-1.2 * X["a"].to_numpy()); stop = r.uniform(200, 1500, 500)
    y, e = np.minimum(t, stop), (t <= stop).astype(int)
    for name, make_model in FAMILIES.items():
        p = make_model().fit(X[:350], y[:350], e[:350]).predict(X[350:])
        assert np.isfinite(p).all() and cindex(y[350:], e[350:], p) > .65, name


def test_recency_fades_and_treats_every_drug_class_alike(tmp_path):
    from recency import recency_table
    make(tmp_path, "train", 120, 2, 5); d, T = load(tmp_path, "train"); A = recency_table(d, T)
    M = dict(T); M["PriorMED"] = T["PriorMED"].assign(PTMEDNAM=T["PriorMED"]["PTMEDNAM"].map({1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}))
    B = recency_table(d, M).rename(columns={f"f_class{k % 6 + 1}": f"f_class{k}" for k in range(1, 7)})
    pd.testing.assert_frame_equal(A, B[A.columns])
    f = A[[c for c in A if c.startswith("f_")]]; assert ((f >= 0) & (f <= 1)).all().all()


def test_pseudo_times_match_leaving_patients_out_one_by_one():
    from freetime import pseudo_times
    r = np.random.default_rng(5); t = r.integers(100, 1500, 60).astype(float); e = r.random(60) < .6

    def area(t, e, h):
        s, out, last, S = t - 99, 0., 0., 1.
        for u in np.unique(s[e & (s < h)]):
            out += S * (u - last); last = u; S *= 1 - ((s == u) & e).sum() / (s >= u).sum()
        return out + S * (h - last)
    for h, got in zip((365., 730., 1095.), pseudo_times(t, e)):
        want = [(60 * area(t, e, h) - 59 * area(np.delete(t, i), np.delete(e, i), h)) / h for i in range(60)]
        assert np.allclose(got, want)


def test_kumo_share_changes_only_its_own_half(tmp_path, monkeypatch):
    """A stand-in replaces the 855 MB network: it ranks by the first column, so only the mixing is checked."""
    class Stand:
        def fit(self, X, t, e): self.c = X.columns[0]; return self
        def predict(self, Q): return -Q[self.c].fillna(0).to_numpy(float)
    make(tmp_path, "train", 200, 2, 5); make(tmp_path, "test", 80, 1, 6); monkeypatch.setattr(submit, "Kumo", Stand)
    d = pd.read_csv(tmp_path / "test.csv"); d.loc[:39, "STUDYTYPE"] = 2; d.to_csv(tmp_path / "test.csv", index=False); a = predict(tmp_path)["prediction"]
    for name, mine in (("TRIAL_KUMO", slice(40, 80)), ("REGISTRY_KUMO", slice(0, 40))):
        with monkeypatch.context() as m:
            m.setattr(submit, name, .5); b = predict(tmp_path)["prediction"]
        moved = ~np.isclose(a, b); assert moved[mine].any() and moved.sum() == moved[mine].sum() and np.isfinite(b).all()


def test_kumo_leaves_out_patients_lost_before_each_date(monkeypatch):
    import kumo, torch
    seen = []
    class Table(pd.DataFrame):
        def drop_columns(self, c): return self.drop(columns=c)
    class sdm:
        class TableTensor:
            @staticmethod
            def from_pandas(df, stypes, device):
                class T:
                    def drop_columns(s, c): return df.drop(columns=c)
                    def __getitem__(s, k): return df[k[1]]
                    x = df
                return T()
    def model(x_context, y_context, x_query, num_estimators, generator):
        seen.append(list(zip(x_context["a"], y_context))); return pd.DataFrame({"no": [.5, .5], "yes": [.5, .5]})
    monkeypatch.setattr(kumo, "network", lambda d=None: (sdm, model, "cpu"))
    X = pd.DataFrame({"a": [0., 1, 2, 3]}); kumo.Kumo().fit(X, [200, 300, 800, 2000], [1, 0, 1, 0]).predict(X[:2])
    assert seen == [[(0., "yes"), (2., "no"), (3., "no")], [(0., "yes"), (2., "no"), (3., "no")], [(0., "yes"), (2., "yes"), (3., "no")]]
