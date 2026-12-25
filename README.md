# Novartis: Breast Cancer Progression Prediction

Code for the [Kaggle competition](https://www.kaggle.com/competitions/novartis-breastcancer):
rank patients by risk of earlier progression, using only the first 99 days of treatment.
Final submissions close on 18 March 2027.

## Status

The pipeline runs end to end on **invented** data. It has not been run on the competition
data yet, so there is no real validation score and nothing has been submitted.

## The problem in short

- The score is the average of two C-indexes: registry patients and clinical trial patients.
- Training has 1,146 registry patients and **no trial patients**, so half the score cannot be
  validated locally.

## Approach

| Half | Model | Why |
|---|---|---|
| Registry | Rank average of clinical Cox, wide ridge Cox and boosted Cox trees | Labels exist, so CV can guide it |
| Trial | Clinical Cox only, shrunk toward published risk factors | Fewer registry-specific patterns to carry over |

Visit counts are kept out of the models because they describe the study schedule, not the
patient. Sources for the published risk factors are in [src/priors.py](src/priors.py).

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python src/validate.py --data data
.venv/bin/python src/submit.py --data data --out submission.csv
```

Download the data from Kaggle after accepting the rules and unzip it into `data/`. It is
excluded from git because the rules forbid sharing it.
