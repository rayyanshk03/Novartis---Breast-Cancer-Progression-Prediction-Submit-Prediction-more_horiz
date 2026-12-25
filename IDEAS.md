# Idea map

Goal: top 3. Board on 2026-12-25: 0.80, 0.79, 0.79 at the top; ours is 0.70.

## What the numbers allow

- **Registry half levels off near 0.65 to 0.66.** Learning curve on our folds: 0.631 with 229 patients, 0.644
  with 916, and an extrapolated 0.654 with 10,000 (`src/curve.py`). This is four noisy points and one recipe.
- **0.82 overall would then need about 0.98 on the trial half.**
- **0.82 needs a very strong signal.** Even with every patient's true risk known, it takes a roughly 100-fold hazard
  ratio between high-risk and low-risk patients (`src/ceiling.py`, invented patients).
- **Published benchmark:** a [Novartis and FDA preprint](https://www.medrxiv.org/content/10.64898/2026.10.09.26364892v1.full)
  reports 0.727 (95% CI 0.641 to 0.799) on 382 held-out trial patients, using clinical, gene expression and blood DNA data.

## Tested on 2026-12-25 (`src/bold.py`)

Change when mixed 30% into the current trial recipe (0.6412 on folds, 0.6323 on shifted groups).

| Idea | From | Folds | Shifted groups |
|---|---|---|---|
| Relearn the ranking on the target patients | Test-time adaptation | +0.001 | +0.002 (6 of 8) |
| Pseudo-labels and retraining | Forum | -0.001 | -0.001 |
| Event x time split | CIBMTR winner | -0.003 | -0.005 |
| Many Cox models on random subsets | Shape of the DREAM prostate winner | -0.004 | -0.005 |
| Student-t time model, quadratic | Forum | -0.003 | -0.007 |
| Student-t time model, linear | Forum | -0.005 | -0.007 |

These are our own simple versions, so a better-tuned version could do better.

### Relearning, tested again on fresh splits (`src/check_relearn.py`)

Setting fixed beforehand: penalty 0.3, 30% share. Notebook: `notebook/submission_relearn.ipynb`. Not submitted yet.

| Test (20 splits each) | Gain on the trial recipe | Splits won |
|---|---|---|
| Fresh folds | +0.0008 | 65% |
| Fresh shifted halves | +0.0014 | 75% |
| Shifted halves, a third of coded columns hidden from training | +0.0015 | 80% |
| The same, hidden columns not given back | +0.0014 | 75% |

The last two rows are almost equal, so learning from columns that are blank in training is not where the gain comes from.
On the final score, which averages two halves, a gain of this size is under 0.001.

## Still open

| Idea | Why it could matter | What it needs |
|---|---|---|
| Relearn on the hidden trial patients | Built and tested, small steady gain (see below) | One submission |
| Documented trial-only column (THERAPY5) and menopausal status | Never varies in training, meaning is documented | Published effect sizes |
| Small-data foundation models | Different kind of model | A licence that allows company use; offline weights |
| Merge with a strong team | Combines independent models | Before 2027-03-11 |

## Search for outside patient data (2026-12-25)

No usable dataset found: none is free, openly licensed, about advanced HR-positive disease on this kind of drug, and
has progression times plus the columns we share. Nothing was downloaded.

| Source | What it has | Why not |
|---|---|---|
| [Project Data Sphere](https://data.projectdatasphere.org/documents/resources_data_user_agreement.pdf) | Real trial patients, free after an application | Agreement calls the data nonpublic and bars sharing it with third parties, so it cannot be attached to a notebook. A [model on five of its breast trials](https://github.com/denizkenankilic/mbc-pfs-calculator) reached 0.60 |
| [curatedBreastData](https://zenodo.org/records/21415886) | About 2,700 samples, CC BY 4.0 | Gene expression; its manual shows no progression times and no CDK4/6 drugs |
| [MSK metastatic study, cBioPortal](https://www.cbioportal.org/study/summary?id=breast_ink4_msk_2021) | 1,365 tumour samples | No outcome times among its clinical fields |
| [Mendeley CDK4/6 set](https://data.mendeley.com/datasets/6xhbthd425/1) | Patients before CDK4/6 treatment, CC BY 4.0 | Described as blood chemistry only; files not opened |
| MSK-CHORD | Large clinical and genomic set | Non-commercial licence, which the hosts advise against |
| AACR GENIE BPC | Breast cancer records | Reviewed access, no redistribution; host answer pending (thread 771698) |
| Vivli, YODA, NCI archive | Trial patients | Controlled access, which the hosts say is generally not acceptable |

Not checked: the Project Data Sphere catalog did not load without an account, and Zenodo and Harvard Dataverse were
only partly searchable.

Published effect sizes are still useful. Removing them from our compact trial model costs 0.003 to 0.004 on our folds.
[Another entrant](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769465) found the opposite with
larger effects taken from the MONALEESA trials.

## Ruled out

- Weighting masked columns by a guessed meaning: the hosts prohibit recovering what they stand for.
- Constant or reversed predictions to read hidden outcomes from the score: unanswered by the hosts, so not used.
- Event counts that run past day 99: the data page says all features stop at day 99.
