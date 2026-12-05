"""Phase 1 of the team plan: patient-level splits, K-fold, one index date per node.

Rules this module enforces (and tests):

  * The unit of splitting is the PATIENT, never the stay. A patient's stays
    (nodes) all land in the same partition. Without this, one admission in
    train and another in test would hand the model the patient's history.
  * A held-out TEST set is cut once, by patient, and never used for tuning.
    K-fold cross-validation (default K=5) runs only on the remaining
    train+validation patients, so hyperparameters are picked on the folds and
    the test set is scored once.
  * Folds are stratified on the outcome, so rare outcomes (celiac, lupus) appear
    in every fold.
  * Every node already carries its prediction (index) date: the node identity is
    (patient_id, prediction_time). `index_dates` returns them so a split can be
    checked against time.

Nothing here touches patient data beyond ids already in memory; it returns
integer positions into the `nodes` list.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


@dataclass
class Splits:
    """Integer positions into the `nodes` list the splits were made from."""

    test: np.ndarray
    folds: list  # list of (train_idx, val_idx) over the non-test nodes
    seed: int

    @property
    def dev(self) -> np.ndarray:
        """Train+validation pool: every non-test node."""
        return np.sort(np.concatenate([self.folds[0][0], self.folds[0][1]]))


def index_dates(nodes: list) -> pd.Series:
    """Prediction (index) date of each node, aligned to `nodes`."""
    return pd.Series([pd.Timestamp(n[1]) for n in nodes], name="index_date")


def make_splits(
    nodes: list,
    y: np.ndarray,
    test_frac: float = 0.2,
    n_folds: int = 5,
    seed: int = 0,
    test_seed: int | None = None,
) -> Splits:
    """Patient-level test split, then stratified patient-grouped K-fold.

    `nodes`: (patient_id, prediction_time) pairs. `y`: 0/1 outcome per node.
    `test_seed` fixes the held-out test patients independently of `seed` (default:
    the same as `seed`). Repeated-seed experiments pass test_seed=0 so every seed
    shares one test set and only the development folds change.
    Raises if any patient straddles two partitions (it cannot, by construction;
    the check is the guard against a future edit)."""
    y = np.asarray(y)
    if len(nodes) != len(y):
        raise ValueError("nodes and y must be the same length")
    groups = np.array([n[0] for n in nodes])
    n_test_splits = max(2, round(1 / test_frac))
    outer = StratifiedGroupKFold(
        n_test_splits, shuffle=True, random_state=seed if test_seed is None else test_seed
    )
    dev_idx, test_idx = next(outer.split(np.zeros(len(y)), y, groups))

    inner = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed + 1)
    folds = []
    for tr, va in inner.split(np.zeros(len(dev_idx)), y[dev_idx], groups[dev_idx]):
        folds.append((dev_idx[tr], dev_idx[va]))

    splits = Splits(test=np.sort(test_idx), folds=folds, seed=seed)
    assert_patient_disjoint(nodes, splits)
    return splits


def assert_patient_disjoint(nodes: list, splits: Splits) -> None:
    pid = np.array([n[0] for n in nodes])
    test_p = set(pid[splits.test])
    for k, (tr, va) in enumerate(splits.folds):
        tr_p, va_p = set(pid[tr]), set(pid[va])
        if tr_p & va_p:
            raise AssertionError(f"fold {k}: a patient is in both train and validation")
        if (tr_p | va_p) & test_p:
            raise AssertionError(f"fold {k}: a test patient leaked into train/validation")


def describe(nodes: list, y: np.ndarray, splits: Splits) -> pd.DataFrame:
    """Aggregate sizes, prevalence and index-date range per partition. Counts
    only: safe to print or save."""
    y = np.asarray(y)
    dates = index_dates(nodes)
    pid = np.array([n[0] for n in nodes])
    parts = {"test": splits.test}
    for k, (_, va) in enumerate(splits.folds):
        parts[f"val_fold{k}"] = va
    rows = []
    for name, idx in parts.items():
        rows.append(
            {
                "partition": name,
                "n_nodes": len(idx),
                "n_patients": len(set(pid[idx])),
                "n_positive": int(y[idx].sum()),
                "prevalence": float(y[idx].mean()),
                "first_index_year": int(dates.iloc[idx].dt.year.min()),
                "last_index_year": int(dates.iloc[idx].dt.year.max()),
            }
        )
    return pd.DataFrame(rows)
