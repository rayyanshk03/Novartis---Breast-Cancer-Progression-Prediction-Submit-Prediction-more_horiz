"""Published risk directions for HR+/HER2- advanced breast cancer on CDK4/6 inhibitors.

Values are log hazard ratios. They
are conservative magnitudes I chose, because the papers give direction or medians only.
  Liver metastases    HR 1.77   doi.org/10.3390/medicina62112275
  Grade 3, short treatment-free interval: worse
                      doi.org/10.1016/j.esmoop.2025.105105, doi.org/10.1002/ijc.70397
  Older age: better   doi.org/10.1002/ijc.70397
  ECOG >= 1, PgR negative, high grade: worse
                      doi.org/10.1038/s41523-018-0094-2
  Prior systemic treatment: worse    doi.org/10.3332/ecancer.2022.1450
METALOC and RECSTATUS are masked. The hosts ruled on 2026-12-23 that their meaning must not be
recovered, so they are used only as numbered codes with effects learned from train.csv, and no
published value is attached to a single code. The liver and PgR results above are not used.
"""
import numpy as np

PRIOR = {
    "g3": np.log(1.35),
    "tfi_short": np.log(1.35),
    "age": np.log(0.92),              # per age bracket
    "ECOG_ECOG_last": np.log(1.20),   # per grade
    "med_advanced": np.log(1.35),
    "n_sites": np.log(1.10),
    # the same risks for the continuous versions used in features.CORE
    "grade": np.log(1.35),            # per grade
    "ecog_any": np.log(1.20),
    "tfi_decay": np.log(1.35) / 0.7,  # 0.7 = rough gap between a short and a long interval
}
