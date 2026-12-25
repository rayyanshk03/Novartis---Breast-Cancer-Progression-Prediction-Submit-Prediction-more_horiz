"""Load the competition tables. Only aggregates should ever be printed."""
from pathlib import Path
import pandas as pd

TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]


def _read(path):
    # An empty table loads as text columns, so force everything but the ID to numbers.
    d = pd.read_csv(path, dtype={"USUBJID": str})
    cols = d.columns.drop("USUBJID")
    d[cols] = d[cols].astype(float)
    return d


def load(root, split):
    root = Path(root)
    main = _read(root / f"{split}.csv")
    return main, {t: _read(root / split / f"{t}.csv") for t in TABLES}
