"""Join the source files into one offline Kaggle notebook: notebook/submission.ipynb

`python src/make_notebook.py TRIAL_RELEARN=0.3 submission_relearn` writes a second notebook with one switch changed.
Several switches are separated by commas; text values keep their quotes: `'TRIAL_CURVES="shrunk"'`.
"""
import json, re, sys
from pathlib import Path
SRC = Path(__file__).parent
MODS = ["data", "features", "priors", "models", "wide", "curves", "varied", "recency", "freetime", "kumo", "adapt", "submit"]


SWITCHES, NAME = ([x.split("=") for x in sys.argv[1].split(",")], sys.argv[2]) if len(sys.argv) == 3 else ([], "submission")


def code(m):
    s = (SRC / f"{m}.py").read_text().split('if __name__ == "__main__":')[0]
    for name, value in SWITCHES if m == "submit" else []:
        s, n = re.subn(rf"^{name} = \S+", f"{name} = {value}", s, flags=re.M)
        assert n == 1, "unknown switch"
    return re.sub(rf"^from ({'|'.join(MODS)}) import .*\n", "", s, flags=re.M).strip()


def cell(kind, s):
    c = {"cell_type": kind, "metadata": {}, "source": s.splitlines(True)}
    return c | ({"outputs": [], "execution_count": None} if kind == "code" else {})


RUN = '''from pathlib import Path
ROOT = next(p.parent for p in Path("/kaggle/input").rglob("train.csv") if (p.parent / "test" / "ECOG.csv").exists())
sub = predict(ROOT)
sample = pd.read_csv(ROOT / "sample_submission.csv", dtype={"USUBJID": str})
assert set(sub["USUBJID"]) == set(sample["USUBJID"]) and sub["USUBJID"].is_unique
assert np.isfinite(sub["prediction"]).all()
sub.to_csv("submission.csv", index=False)
print("submission.csv written:", len(sub), "rows")'''
nb = {"cells": [cell("markdown", "# Novartis PFS ranking\nRegistry patients: half compact blend (prior-shrunk Cox, boosted Cox trees, SVR), half wide panel. "
                     "Trial patients: mostly the wide panel (four learners, one vote each), mixed with a compact Cox.\n\nThe wide panel follows the design of two public "
                     "Apache 2.0 notebooks: prvsiyan, *Breasts and Hope*, and kalidenaiarys, *Clinical Cox domain ranks*. "
                     "Masked columns are used only as numbered codes.\n\nWhen the `VARIED` switches are on, half of each ranking comes from five other kinds of model (kernels, "
                     "CatBoost failure times, CatBoost Cox, progressed before day h, interval hazard). Their types and settings follow *Breasts and Hope* and the authors it "
                     "credits: caoyupeng, Roman M, AlekseiProvorov and goodpjw2008 (all Apache 2.0), without the features that give masked codes a meaning.\n\nWhen the `RECENCY` switches are on, half of the final ranking comes from a small "
                     "table where earlier treatment fades with time, after goodpjw2008, *Two-study survival blend* (Apache 2.0). All six masked drug classes are treated alike.\n\nWhen `TRIAL_FREETIME` is on, that share of the trial ranking comes from a model of expected progression-free time, after AlekseiProvorov (Apache 2.0).\n\nWhen the `KUMO` switches are on, that share comes from NVIDIA's pretrained *Kumo Tabular* (weights OpenMDW 1.1, code Apache 2.0), used as published, with one question per year as in aikhmelnytskyy's notebook (Apache 2.0). Its files are checked against the published fingerprints."),
                *[cell("code", code(m)) for m in MODS], cell("code", RUN)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell{i}"
out = SRC.parent / "notebook"; out.mkdir(exist_ok=True)
(out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1)); print("wrote", out / f"{NAME}.ipynb")
