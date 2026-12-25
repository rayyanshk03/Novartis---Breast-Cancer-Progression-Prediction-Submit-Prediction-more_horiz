"""Join the source files into one offline Kaggle notebook: notebook/submission.ipynb"""
import json, re
from pathlib import Path
SRC = Path(__file__).parent
MODS = ["data", "features", "priors", "models", "wide", "adapt", "submit"]


def code(m):
    s = (SRC / f"{m}.py").read_text().split('if __name__ == "__main__":')[0]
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
                     "Masked columns are used only as numbered codes."),
                *[cell("code", code(m)) for m in MODS], cell("code", RUN)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell{i}"
out = SRC.parent / "notebook"; out.mkdir(exist_ok=True)
(out / "submission.ipynb").write_text(json.dumps(nb, indent=1)); print("wrote", out / "submission.ipynb")
