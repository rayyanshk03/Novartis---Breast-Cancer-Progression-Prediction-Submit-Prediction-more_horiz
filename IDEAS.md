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

Setting fixed beforehand: penalty 0.3, 30% share. Notebook: `notebook/submission_relearn.ipynb`.

**Public result (Version 7, 2026-12-28): 0.71, rank 2,083 to 1,869, our best.** It differs from Version 5 in two ways, both in the trial half: 35% compact Cox and
30% relearned on the trial patients. Version 8 has the same compact Cox plus the new models, without relearning, and stayed at 0.70, so relearning is the likelier cause. One score cannot
prove it: the step is smaller than the public noise (about 0.025). Version 6 (compact Cox only) would separate the two.

| Test (20 splits each) | Gain on the trial recipe | Splits won |
|---|---|---|
| Fresh folds | +0.0008 | 65% |
| Fresh shifted halves | +0.0014 | 75% |
| Shifted halves, a third of coded columns hidden from training | +0.0015 | 80% |
| The same, hidden columns not given back | +0.0014 | 75% |

The last two rows are almost equal, so learning from columns that are blank in training is not where the gain comes from.
On the final score, which averages two halves, a gain of this size is under 0.001.

## Outside review: five more ideas (2026-12-26)

A second AI model (GPT-6.3 Astra) read this repository and proposed five ideas. Each was swapped into the trial recipe
(`src/transfer.py`): 10 folds plus seven shifted tests, such as fewer visits, missing tables and shorter follow-up.

| Idea | Folds | Mean of shifted tests | Verdict |
|---|---|---|---|
| Shrunken trajectories (mixed model per measurement) | +0.0039 | +0.0034 | Retested below |
| Same score when a patient is seen less often (penalty on the Cox member) | +0.0013 | +0.0013 | Small |
| The same, by training on thinned copies | +0.0010 | +0.0009 | Small |
| Shares of coded counts, added / instead of counts | -0.0002 / 0.0000 | +0.0001 / +0.0002 | No effect |
| Timeline of earlier treatment | -0.0009 | -0.0010 | Hurts; only 318 patients have two finished drugs |
| Pair ranking with weights for lost follow-up | -0.0011 | -0.0011 | Hurts, same as without weights |
| Ablation: no blank flags / no minimum and maximum | +0.0006 / +0.0008 | +0.0008 / +0.0008 | Small |

Retest on 30 fresh folds and 24 fresh shifted halves (`src/check_measures.py`), with controls:

| Repeated measurements in the wide panel | Registry recipe, folds | Trial recipe, folds | Trial recipe, halves |
|---|---|---|---|
| Shrunken | +0.0013 | +0.0016 | +0.0030 (won 92%) |
| Left out | +0.0030 | +0.0042 | +0.0059 (won 88%) |

Every patient-bootstrap interval on these folds includes zero. Leaving the measurements out does better than shrinking them,
so much of the gain comes from having fewer noisy columns. Local tests also preferred the compact model to the wide panel,
and the leaderboard said the opposite, so the trial half keeps them in shrunken form.

Candidate: `notebook/submission_curves.ipynb` leaves them out for registry patients and shrinks them for trial patients.
Expected gain on the final score is about 0.002 to 0.003. Not submitted.

The review's criticisms, checked:

- Right: the ridge member carries 147 blank flags next to 202 columns. Removing them gained 0.0006 to 0.0008.
- Right: `check_wide.py` tests a half-and-half mix, while the submission uses 65/35. `src/transfer.py` matches the submission exactly, apart from using one boosting seed.
- Right, small: 47 of 335 "trial-like" patients have no baseline ECOG. That group is only a diagnostic.
- Right, tiny: the two baseline definitions give a different weight for 6 of 1,073 patients.

## Different kinds of model (2026-12-28)

The public blend that scores 0.72 mixes about ten kinds of model; ours were nearly all ridge Cox and boosted Cox. Five more kinds
were built in `src/varied.py` on a compact table: kernels, CatBoost failure times, CatBoost Cox, "progressed before day h?" and an
interval hazard. Equal votes, no tuning. Half of each recipe's ranking now comes from them; the registry's wide panel also drops the
repeated measurements. The mix was chosen on seed 6100, then tested once on seed 7700 (50 folds, 24 shifted halves, `src/check_varied.py`).

| Recipe | Folds, before | Folds, after | Folds won | Shifted halves | Patient bootstrap (95%) |
|---|---|---|---|---|---|
| Registry | 0.6443 | 0.6529 (+0.0086) | 82% | +0.0065 | +0.0025 to +0.0150 |
| Trial | 0.6424 | 0.6502 (+0.0078) | 88% | +0.0057 | +0.0027 to +0.0123 |

This is the first change whose interval excludes zero. All tests use registry patients, so the size of the gain on real trial patients is unknown.

**Public result (Version 8, 2026-12-28): 0.70, rank unchanged.** Rank follows the unrounded score, so Version 8 is probably no better than
Version 5 on the public 35%. That sample is small (score noise of about 0.025), so this neither confirms nor rules out a gain of 0.008.

Left out on purpose: the public notebooks' products with a "liver", "PR negative" or "bone only" column (guessed meanings of masked codes),
and their second stage, which solves weights from past public scores.

Board on 2026-12-28: 0.83, 0.83, 0.82 at the top; ours 0.70, rank 2,078. Several teams asked the hosts to check the hidden trial data for a
leak, because 0.80 needs about 0.94 on the trial half ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/773131)). No host answer yet.

## SurvivalPFN (2026-12-28): not used

SurvivalPFN v0.1 (Apache 2.0) is a transformer trained on synthetic survival tables. Tested with five versions of our inputs
(`src/pfn.py`, `src/check_pfn.py`), on the seed 6100 splits, against the Version 8 mixes.

| | Folds | Shifted halves |
|---|---|---|
| Version 8, trial recipe | 0.6498 | 0.6420 |
| SurvivalPFN alone, best of five inputs (smallest table) | 0.6318 | 0.6270 |
| Trial recipe + 15% of that | 0.6498 (0.0000) | 0.6427 (+0.0006) |
| Trial recipe + 30% of that | 0.6486 (-0.0012) | 0.6425 (+0.0004) |

The other four inputs lowered both recipes at every share tried (15%, 30%, 50%). The best case is a tie, and it was picked from five, so
it was not run on the second set of splits and no notebook was built. In the public 0.72 blend it has only about 7% of the trial ranking.
Real trial patients could still differ: these tests only have registry patients.

To rerun: install `torch`, `omegaconf` and `huggingface_hub`, and set `PFN_PATH` to a folder with the authors' code and weights.

## The new models on the full table (2026-12-28): not used

The five kinds of model from Version 8 were refitted on every column (491) and without the event and drug code columns (228), because a
wide table had raised the public score before (`src/check_full.py`, seed 6100: 50 folds, 24 shifted halves). The rule was set before
the results: submit once if about as good as Version 8 or better, drop if clearly worse.

| Trial recipe, second half made of | Folds | Shifted halves | Halves won |
|---|---|---|---|
| Compact table, 81 columns (Version 8) | 0.6498 | 0.6420 | |
| All 491 columns | 0.6416 (-0.0082) | 0.6345 (-0.0076) | 0 of 24 |
| 228 columns | 0.6420 (-0.0078) | 0.6346 (-0.0074) | 0 of 24 |
| Compact and all, averaged | 0.6464 (-0.0035) | 0.6390 (-0.0030) | 0 of 24 |

The registry recipe also lost each time (-0.002 to -0.007). Dropped, so not run on the second set of splits. The rankings agree about 0.98
with Version 8, so a submission would probably have changed little. The wide panel also looked worse locally before it scored better in
public, so this does not prove the wide versions are worse on real trial patients.

## Recency model (2026-12-28): submitted as Version 9

goodpjw2008's registry model ("Two-study survival blend", Apache 2.0), rebuilt in `src/recency.py`: a 59-column table where earlier treatment
fades as exp(-years), "progressed before day h?" classifiers and a line fitted on pairs. The original singles out one masked drug class; here all
six are treated alike. Share and recipe were chosen on seed 6100, then run once on seed 7700 (`src/check_recency.py`).

| Seed 7700 | Version 8, folds | With 50% recency model | Folds won | Shifted halves | Patient bootstrap (95%) |
|---|---|---|---|---|---|
| Registry | 0.6529 | 0.6570 (+0.0040) | 80% | +0.0022 | -0.0004 to +0.0080 |
| Trial recipe | 0.6502 | 0.6557 (+0.0055) | 82% | +0.0028 | +0.0009 to +0.0094 |

Alone it scores 0.6560 on registry folds, better than any other single model here. The registry interval just includes zero. Rankings agree about 0.98
with Version 8, and Version 8's larger local gain did not show in public, so expect little visible change.

**Public result (Version 9, 2026-12-28): 0.70, rank unchanged.** Kaggle still lists Versions 8 and 5 as the two best, so Version 9 is probably no better than
either on the public 35%. Two confirmed local gains in a row have not shown in public. Local tests hold registry patients only; the one change that clearly
raised the public score (0.68 to 0.70) was to the trial half, and it looked worse locally.

## Building on Version 7 (2026-12-28): two candidates

How much of the ranking should be relearned on the ranked patients? Gains over no relearning, penalty 0.3 (`src/check_share.py`, 74 splits each on seeds 6100 / 7700):

| Recipe | Share | Folds | Shifted halves |
|---|---|---|---|
| Trial half of Version 7 | 30% (Version 7) | +0.0008 / +0.0006 | +0.0010 / +0.0016 |
| | 60% | +0.0009 / +0.0005 | +0.0010 / +0.0024 |
| | 100% | -0.0004 / -0.0005 | -0.0008 / +0.0015 |
| Registry half of Version 9 | 30% | -0.0005 / -0.0007 | +0.0002 / +0.0004 |

- `notebook/submission_relearn60.ipynb`: Version 7 with a 60% share. On a stand-in test set its trial ranking agrees 0.997 with Version 7, so expect little change.
- `notebook/submission_combined.ipynb`: the trial half of Version 7 with the registry half of Version 9. Its registry ranking agrees 0.96 with Version 7.

Version 6 (Version 7 without relearning) is the control. All gains here are small and none is clearly beyond luck.

## Progression-free time model (2026-12-28): next candidate

A model of expected progression-free time up to one, two and three years, after AlekseiProvorov (Apache 2.0): `src/freetime.py`, `src/check_freetime.py`. It agrees only 0.82 with
our ranking, where our other variants agree about 0.98. The 30% share is the public author's, fixed before testing. The table without vital signs and the trial-only use were chosen on seed 6100
and checked once on seed 7700.

| Change | Seed 6100: folds / shifted halves | Seed 7700: folds / shifted halves |
|---|---|---|
| Trial half of Version 7, 30% | +0.0021 / +0.0013 | +0.0024 / +0.0018 |
| The same with vital signs and ECG added | -0.0010 / -0.0007 | +0.0003 / -0.0002 |
| Registry half of Version 9, 30% | -0.0021 / -0.0022 | not used |

Patient bootstrap of the fold gain: 95% -0.0016 to +0.0054 and -0.0009 to +0.0055, so luck is not ruled out. These are registry patients ranked with the trial recipe.
Notebook: `notebook/submission_freetime.ipynb` (Version 7 with this one change). On a stand-in test set its trial ranking agrees 0.99 with Version 7.

## NVIDIA's Kumo Tabular (2027-01-02): next candidate, Version 13

[Kumo Tabular](https://huggingface.co/nvidia) is a transformer already trained by NVIDIA on other tables (weights OpenMDW 1.1, code Apache 2.0). It is not
trained again here: it reads our training patients as examples and answers "progressed within 1, 2, 3 years?" for a new one. Asking it per year follows
aikhmelnytskyy's public notebook (Apache 2.0). Our three input tables and the check are our own (`src/kumo.py`, `src/check_kumo.py`).

The recipe was chosen on seed 6100 and then fixed: mean over three short tables, half of each ranking. Seed 7700 was run once to confirm it.

| Change in C-index (74 splits each) | Seed 6100, folds / shifted halves | Seed 7700, folds / shifted halves | Splits better, seed 7700 |
|---|---|---|---|
| Kumo alone | 0.6506 / 0.6393 | 0.6506 / 0.6361 | |
| Trial recipe of Version 12 + Kumo | +0.0042 / +0.0015 | +0.0044 / +0.0016 | 84% / 71% |
| Registry recipe of Version 7 + Kumo | +0.0053 / +0.0035 | +0.0052 / +0.0030 | 86% / 88% |
| Registry recipe of Version 9 + Kumo | no gain | not run | |

The trial recipe is measured on registry patients, because no trial outcomes are available. Earlier local gains of this size (Versions 8 and 9) did not show in public.
Notebook: `notebook/submission_kumo.ipynb`. To run it offline, attach the public Kaggle dataset `aikhmelnytskyy/kumo-tabular-offline`; the weights and the package are
checked against the published fingerprints before use.
Version 13 ran on Kaggle in 95 seconds and its six sample predictions match the ones made here. On a stand-in test of 920 patients it took 13 minutes on a Mac and 5.2 GB of graphics memory.

## How did similar patients do? (2027-01-02): not used

After aikhmelnytskyy's "women alike" (Apache 2.0): forests guess each block of columns from the others, without outcomes, and patients who share leaves count as
similar. The new column is how the 50 most similar training patients did. Ours groups columns by source table only (`src/alike.py`, `src/check_alike.py`).

| Seed 6100, 74 splits | Folds | Shifted halves |
|---|---|---|
| The column alone | 0.6030 | 0.6010 |
| Kernel models with it | -0.0003 | +0.0005 |
| Kernel models with it shuffled (control) | -0.0006 | -0.0005 |
| Version 13's registry recipe + 10% of it | -0.0001 | +0.0009 |

The author reports +0.0087 on a small neural network with other columns. That did not carry over to our models, so it was not run on the second seed.

## Still open

| Idea | Why it could matter | What it needs |
|---|---|---|
| Relearn on the hidden trial patients | Built and tested, small steady gain (see below) | One submission |
| Documented trial-only column (THERAPY5) and menopausal status | Never varies in training, meaning is documented | Published effect sizes |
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
