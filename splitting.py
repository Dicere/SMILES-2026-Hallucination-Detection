"""
splitting.py — 5-fold stratified CV with inner 90/10 split for threshold tuning.

Each fold returns (idx_train, idx_val, idx_test):
- idx_train: 90% of outer-train fold (used to fit probe)
- idx_val:   10% of outer-train fold (used by evaluate_fold to tune
             threshold via probe.fit_hyperparameters)
- idx_test:  20% of total (held-out test split)

The val split enables accuracy-optimal threshold tuning per fold.
Without it, predict() defaults to threshold=0.5 which is suboptimal for accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

INNER_VAL_FRAC = 0.10  # 10% of train fold reserved for threshold tuning


def split_data(
    y: np.ndarray,
    df: pd.DataFrame | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    """5-fold stratified CV with 90/10 inner split for threshold tuning.

    Returns 5 (idx_train, idx_val, idx_test) tuples where idx_val is a
    stratified 10% holdout from the outer-train fold. evaluate.py uses
    idx_val to call probe.fit_hyperparameters which tunes the decision
    threshold for accuracy.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    splits = []
    for idx_train_outer, idx_test in skf.split(np.arange(len(y)), y):
        # Stratified inner split: 90% train, 10% val for threshold tuning
        idx_train, idx_val = train_test_split(
            idx_train_outer,
            test_size=INNER_VAL_FRAC,
            stratify=y[idx_train_outer],
            random_state=random_state,
        )
        splits.append((idx_train, idx_val, idx_test))
    return splits
