"""Fit the model to the patients it has to rank, using their features only (never outcomes).

The hosts said on 2026-12-23 (discussion 771221) that unsupervised use of test features is
generally acceptable when it runs inside the notebook on the data given at rerun.
"""
import numpy as np
import pandas as pd


def align(train, test, least=12):
    """Put each many-valued test column on the training scale by matching quantiles.

    A trial that writes down every drug has larger counts for everybody. Only a patient's place
    inside their own study matters for the score, so that place is what is kept.
    """
    out = test.copy()
    for c in test:
        a, b = train[c].dropna(), test[c].dropna()
        if a.nunique() > least and b.nunique() > least:
            out.loc[b.index, c] = np.quantile(a, (b.rank() - .5) / len(b))
    return out


def similarity(train, test, power=0.5, seed=0):
    """Weights that favour training patients who look like the test patients."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import cross_val_predict
    Z = pd.concat([train, test]); Z = Z.fillna(train.median()).fillna(0)
    y = np.r_[np.zeros(len(train)), np.ones(len(test))]
    m = ExtraTreesClassifier(300, min_samples_leaf=10, n_jobs=-1, random_state=seed)
    p = cross_val_predict(m, Z, y, cv=5, method="predict_proba")[:len(train), 1].clip(.02, .98)
    w = (p / (1 - p)) ** power
    return w / w.mean()


def relearn(test, score, lam=0.3, least=10):
    """Fit the current ranking again on the target patients' own columns, with a ridge penalty.

    No outcome is used. A column that never varies in training can take part here, by its number
    only: it gains weight if patients who have it already rank high or low for other reasons.
    """
    Z = test.fillna(test.median())
    Z = Z[[c for c in Z if Z[c].nunique() > 1 and len(Z) - Z[c].value_counts().iloc[0] >= least]]
    Z = ((Z - Z.mean()) / Z.std()).clip(-4, 4).to_numpy()
    y = np.asarray(score, float); y = y - y.mean()
    return Z @ np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ y)
