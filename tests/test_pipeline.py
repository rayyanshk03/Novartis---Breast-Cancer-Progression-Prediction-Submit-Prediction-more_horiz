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
