# Novartis: Breast Cancer Progression Prediction

Code for the [Kaggle competition](https://www.kaggle.com/competitions/novartis-breastcancer):
rank patients by risk of earlier progression, using only the first 99 days of treatment.
Final submissions close on 18 March 2027.

## Status

| Date | Submission | Public score |
|---|---|---|
| 2026-12-25 | Compact registry blend + compact trial Cox | 0.68 |
| 2026-12-25 | Same registry blend + wide trial panel | 0.70 |
| 2026-12-25 | Half compact, half wide registry + wide trial panel | 0.70, rank up from 2,345 to 1,726 |
| 2026-12-28 | Five other kinds of model mixed into both halves (Version 8) | 0.70, rank unchanged (2,078 before, 2,081 after) |
| 2026-12-28 | Recency model mixed into both halves (Version 9) | 0.70, rank unchanged (2,083) |
| 2026-12-28 | Version 5 + compact Cox mixed into the trial half + ranking relearned on the trial patients (Version 7) | **0.71**, rank up from 2,083 to 1,869 |
| 2027-01-01 | Version 7 + 30% progression-free time model in the trial half (Version 12) | 0.71 |
| 2027-01-01 | Version 7's trial half + Version 9's registry half (Version 10) | 0.70 |
| 2027-01-01 | Version 7 without relearning on the trial patients (Version 6) | 0.71, rank 2,289 before these three, 1,858 after |

The most complex version is [notebook/submission_recency.ipynb](notebook/submission_recency.ipynb) (Version 9). It adds a model where earlier treatment
fades with time (`src/recency.py`) to [notebook/submission_varied.ipynb](notebook/submission_varied.ipynb) (Version 8). Versions 8 and 9 gained 0.008 and
about 0.005 on local tests, and neither gain showed in public. `submission_curves.ipynb` was
never submitted.

**Best so far:** 0.71, from Versions 6, 7 and 12. One of the two new ones is a little better in the decimals Kaggle hides, because the rank rose
from 2,289 to 1,858. Version 6 also reached 0.71, so the compact Cox in the trial half explains at least part of the earlier step from 0.70, not only the relearning.
Version 10 fell to 0.70: Version 9's registry half gains in local tests but has not helped in public.
Version 12 is [submission_freetime.ipynb](notebook/submission_freetime.ipynb), with a progression-free time model after AlekseiProvorov (Apache 2.0, `src/freetime.py`);
Version 7 is [submission_relearn.ipynb](notebook/submission_relearn.ipynb). Version 11, [submission_relearn60.ipynb](notebook/submission_relearn60.ipynb), is saved but not submitted.

**Next candidate:** Version 13, [submission_kumo.ipynb](notebook/submission_kumo.ipynb), saved on Kaggle and not submitted yet. Half of each ranking comes from NVIDIA's pretrained
Kumo Tabular (`src/kumo.py`). It gained 0.0044 (trial recipe) and 0.0052 (registry recipe) on a second set of splits that played no part in choosing it.

Local checks:

| Recipe | Registry CV (10 x 5 folds) | Transfer tests (mean of 7) |
|---|---|---|
| Registry half: Cox + boosted trees + SVR | 0.6430 | 0.6280 |
| Trial half, first submission: Cox shrunk toward 6 published risks | 0.6413 | 0.6343 |
| Trial half, now: wide panel (4 x 5 folds) | 0.6334 | 0.6166 |

The wide panel is worse on these local tests. It is used anyway because public notebooks report that
wide panels do better on the real trial patients, and our own score rose from 0.68 to 0.70 when
only that half changed. `src/check_wide.py` scores both recipes on the same folds.

On the registry half, the 50/50 mix ties with the compact blend (0.6455 against 0.6453, 6 x 5 folds,
`src/check_registry.py`). On the leaderboard it moved the full score up, though not the second decimal.

Adapting to the test patients (`src/adapt.py`, `src/check_adapt.py`): matching column scales did not help
(-0.001) and weighting similar patients gained 0.004 on average, nearly all from one of nine groups.

What the score can realistically reach, and the ideas tested so far, are in [IDEAS.md](IDEAS.md).

Repeated measurements add noise to the wide panel: leaving them out gained 0.003 on registry folds, and shrinking each
patient's trend gained 0.003 on shifted groups (`src/curves.py`, `src/check_measures.py`). Both are within the range of luck.

An earlier test of day-by-day classifiers, a boosted time model and a linear pair model lowered the registry mix by 0.002 to
0.004 (`src/check_diverse.py`). Those were XGBoost and linear versions on the wide table. CatBoost and kernel versions on a compact
table with fading treatment times do help.

Transfer tests train on one kind of patient and score another. They stand in for the trial
half, which has no labels. These numbers are a little optimistic: features were chosen after
looking at all the training patients, and two of the prior sources describe the RIBANNA
registry, which may include the same patients.

## The problem in short

- The score is the average of two C-indexes: registry patients and clinical trial patients.
- Training has 1,146 registry patients and **no trial patients**, so half the score cannot be
  validated locally.

## Approach

| Half | Model | Why |
|---|---|---|
| Registry | Half compact blend (Cox, boosted Cox trees, SVR), half wide panel | Ties on local folds; public results favour wide models |
| Trial | 65% wide panel (ridge Cox, two boosted Cox models, extra trees, equal votes), 35% compact Cox | The mix beat the panel alone in all 9 shifted patient groups |

Visit counts are kept out of the models because they describe the study schedule, not the
patient. Sources for the published risk factors are in [src/priors.py](src/priors.py).

The wide panel in [src/wide.py](src/wide.py) follows the design of two public Apache 2.0 Kaggle notebooks:
prvsiyan, *Breasts and Hope*, and kalidenaiarys, *Clinical Cox domain ranks*. The code is our own.
The model types in [src/varied.py](src/varied.py) also follow *Breasts and Hope* and the authors it credits (caoyupeng, Roman M,
AlekseiProvorov, goodpjw2008; Apache 2.0), without its features that give masked codes a clinical meaning.
The model in [src/recency.py](src/recency.py) follows goodpjw2008, *Two-study survival blend* (Apache 2.0), with all masked drug classes treated alike.
The model in [src/kumo.py](src/kumo.py) is NVIDIA's Kumo Tabular as published (weights OpenMDW 1.1, code Apache 2.0), asked one question per year after aikhmelnytskyy (Apache 2.0).
Masked columns are used only as numbered codes.

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python src/validate.py --data data
.venv/bin/python src/final_check.py
.venv/bin/python src/make_notebook.py
```

Download the data from Kaggle after accepting the rules and unzip it into `data/`. It is
excluded from git because the rules forbid sharing it.
