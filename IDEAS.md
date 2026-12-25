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

## Still open

| Idea | Why it could matter | What it needs |
|---|---|---|
| Train on real trial patients | The only way to learn the trial half directly | A free public dataset with progression times; host answer on stacking rows (thread 772050) |
| Relearn on the hidden trial patients | Only tested idea that helped; can use columns that are blank in training | One submission |
| Documented trial-only column (THERAPY5) and menopausal status | Never varies in training, meaning is documented | Published effect sizes |
| Small-data foundation models | Different kind of model | A licence that allows company use; offline weights |
| Merge with a strong team | Combines independent models | Before 2027-03-11 |

## Ruled out

- Weighting masked columns by a guessed meaning: the hosts prohibit recovering what they stand for.
- Constant or reversed predictions to read hidden outcomes from the score: unanswered by the hosts, so not used.
- Event counts that run past day 99: the data page says all features stop at day 99.
