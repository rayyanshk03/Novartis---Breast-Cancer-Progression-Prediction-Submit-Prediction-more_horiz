# Novartis: Breast Cancer Progression Prediction

Code for the [Kaggle competition](https://www.kaggle.com/competitions/novartis-breastcancer):
rank patients by risk of earlier progression, using only the first 99 days of treatment.
Final submissions close on 18 March 2027.

## Status

First submission notebook is ready: [notebook/submission.ipynb](notebook/submission.ipynb).

| Date | Submission | Public score |
|---|---|---|
| 2026-12-25 | Notebook version 3, both recipes below | 0.68 |

Local checks:

| Recipe | Registry CV (10 x 5 folds) | Transfer tests (mean of 7) |
|---|---|---|
| Registry half: Cox + boosted trees + SVR | 0.6430 | 0.6280 |
| Trial half: Cox shrunk toward 6 published risks | 0.6413 | 0.6343 |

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
| Registry | Rank average of compact Cox, boosted Cox trees and SVR | Labels exist, so CV can guide it |
| Trial | Clinical Cox only, shrunk toward published risk factors | Fewer registry-specific patterns to carry over |

Visit counts are kept out of the models because they describe the study schedule, not the
patient. Sources for the published risk factors are in [src/priors.py](src/priors.py).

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
