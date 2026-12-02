"""Train and score one (model, features, graph) cell on the patient-level folds.

`run_cell` trains once per fold on that fold's TRAIN nodes and scores its
VALIDATION nodes: AUROC, AUPRC and F1. The held-out test set is not touched
(`score_test` exists for the final run). Fixed hyperparameters, no early
stopping, so no validation information chooses anything inside a fold.

F1 uses a label-free threshold: the top `train prevalence` share of scores is
called positive.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ehrgraph.gnn.models import build_model

HPARAMS = {"epochs": 150, "lr": 0.01, "weight_decay": 5e-4, "hidden": 64, "dropout": 0.5}


def metrics(y_true: np.ndarray, score: np.ndarray, prevalence: float) -> dict:
    k = max(1, int(round(prevalence * len(score))))
    pred = np.zeros(len(score), dtype=int)
    pred[np.argsort(-score)[:k]] = 1
    return {
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
        "f1": float(f1_score(y_true, pred)),
    }


def standardize_on(x: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    mu = x[fit_idx].mean(axis=0)
    sd = x[fit_idx].std(axis=0)
    sd[sd < 1e-8] = 1.0
    return ((x - mu) / sd).astype(np.float32)


def fit_predict(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    edge_index: np.ndarray,
    train_idx: np.ndarray,
    seed=0,
    scale_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Scores for EVERY node from a model trained on `train_idx` labels only.

    `scale_idx`: nodes whose FEATURES set the standardisation (default: `train_idx`).
    The few-shot runs pass the whole training pool here, because ten labelled nodes
    cannot give a stable mean and spread; no label of a non-training node is read."""
    import torch

    torch.manual_seed(seed)
    xs = torch.from_numpy(standardize_on(x, train_idx if scale_idx is None else scale_idx))
    ei = torch.from_numpy(edge_index.astype(np.int64))
    yt = torch.from_numpy(y.astype(np.float32))
    tr = torch.from_numpy(train_idx)
    model = build_model(name, xs.shape[1], HPARAMS["hidden"], HPARAMS["dropout"])
    opt = torch.optim.Adam(
        model.parameters(), lr=HPARAMS["lr"], weight_decay=HPARAMS["weight_decay"]
    )
    pos_weight = torch.tensor((1 - y[train_idx].mean()) / max(y[train_idx].mean(), 1e-6))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(HPARAMS["epochs"]):
        model.train()
        opt.zero_grad()
        # models that read no edge only need the labelled rows during training
        out = model(xs[tr], ei) if name in ("lr", "mlp") else model(xs, ei)[tr]
        loss = loss_fn(out, yt[tr])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(xs, ei).numpy()


def run_cell(name: str, x: np.ndarray, y: np.ndarray, edge_index: np.ndarray, folds, seed=0):
    """Per-fold validation metrics for one model on one feature matrix."""
    rows = []
    for k, (tr, va) in enumerate(folds):
        s = fit_predict(name, x, y, edge_index, tr, seed)
        rows.append({"fold": k, **metrics(y[va], s[va], float(y[tr].mean()))})
    return rows


def score_test(name: str, x, y, edge_index, dev_idx, test_idx, seed=0) -> dict:
    """Final scoring: train on every non-test node, score the test set once."""
    s = fit_predict(name, x, y, edge_index, dev_idx, seed)
    return metrics(y[test_idx], s[test_idx], float(y[dev_idx].mean()))
