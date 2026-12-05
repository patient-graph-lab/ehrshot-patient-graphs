"""Few-shot runs: the same models, but only k labelled stays per class.

The question: does the network help when labels are scarce? (The Project 1
report named this as the next step; EHRSHOT's own benchmark is few-shot.)

For each development fold the training pool is cut down to `k` positive and
`k` negative stays, drawn at random. The model sees every node's features and
every edge (transductive, like the full-label runs), but only those 2k labels
enter the loss. Everything is scored on the fold's validation nodes. The
held-out test patients are not touched.

Choices that keep the comparison fair:
  - the SAME 2k labelled stays are used for every model, graph and feature set
    within a (seed, fold, k), so differences come from the model, not the draw;
  - hyperparameters are the full-label ones, fixed in advance (no tuning is
    possible with ten labels, and tuning per condition would favour one);
  - standardisation uses the features of the whole training pool (no labels),
    not only the 2k labelled stays, which are too few to give a stable spread.
"""

from __future__ import annotations

import numpy as np

from ehrgraph.gnn.train import fit_predict, metrics

BUDGETS = (5, 10, 20, 50)
#: k = 0 means "no cut": every training label, the full-label reference point.
FULL = 0


def sample_k_shot(y: np.ndarray, train_idx: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k positive and k negative positions from `train_idx` (all of a class if it has fewer)."""
    rng = np.random.default_rng(seed)
    train_idx = np.asarray(train_idx)
    pos = train_idx[y[train_idx] == 1]
    neg = train_idx[y[train_idx] == 0]
    take = [rng.choice(g, size=min(k, len(g)), replace=False) for g in (pos, neg)]
    return np.sort(np.concatenate(take))


def run_fewshot(name, x, y, edge_index, folds, k: int, seed: int) -> list[dict]:
    """Per-fold validation metrics for one model trained on k labelled stays per class."""
    rows = []
    for fold, (tr, va) in enumerate(folds):
        sub = (
            np.sort(np.asarray(tr))
            if k == FULL
            else sample_k_shot(y, tr, k, seed=seed * 1000 + fold * 10 + k)
        )
        s = fit_predict(name, x, y, edge_index, sub, seed, scale_idx=tr)
        rows.append(
            {"fold": fold, "n_labelled": len(sub), **metrics(y[va], s[va], float(y[sub].mean()))}
        )
    return rows
