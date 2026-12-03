"""Train and score one (model, features, graph) cell on the patient-level folds.

`run_cell` trains once per fold on that fold's TRAIN nodes and scores its
VALIDATION nodes: AUROC, AUPRC and F1. The held-out test set is not touched
(`score_test` exists for the final run). Fixed hyperparameters, no early
stopping, so no validation information chooses anything inside a fold.

F1 uses a label-free threshold: the top `train prevalence` share of scores is
called positive.
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ehrgraph.gnn.models import build_model

HPARAMS = {"epochs": 150, "lr": 0.01, "weight_decay": 5e-4, "hidden": 64, "dropout": 0.5}


def device():
    """The GPU if there is one (set EHRGRAPH_DEVICE=cpu to force the CPU)."""
    import torch

    if os.environ.get("EHRGRAPH_DEVICE", "auto") != "cpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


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
    hp: dict | None = None,
    eval_edge_index: np.ndarray | None = None,
) -> np.ndarray:
    """Scores for EVERY node from a model trained on `train_idx` labels only.

    `scale_idx`: nodes whose FEATURES set the standardisation (default: `train_idx`).
    The few-shot runs pass the whole training pool here, because ten labelled nodes
    cannot give a stable mean and spread; no label of a non-training node is read.
    `hp`: hyperparameters overriding `HPARAMS` (epochs, lr, weight_decay, hidden, dropout).
    `eval_edge_index`: the links to use when scoring, if different from the training links
    (the inductive check: test stays and their links are absent in training and attached
    only here). Not allowed for SGC, which caches the training-time propagation."""
    import torch

    hp = {**HPARAMS, **(hp or {})}
    if name == "lp":
        return label_propagation(y, edge_index, train_idx, len(y))

    torch.manual_seed(seed)
    if eval_edge_index is not None and name == "sgc":
        raise ValueError("SGC caches its propagation, so it cannot use separate evaluation links")
    dev = device()
    xs = torch.from_numpy(standardize_on(x, train_idx if scale_idx is None else scale_idx)).to(dev)
    ei = torch.from_numpy(edge_index.astype(np.int64)).to(dev)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    tr = torch.from_numpy(np.asarray(train_idx)).to(dev)
    model = build_model(name, xs.shape[1], hp["hidden"], hp["dropout"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    pos_weight = torch.tensor(
        float((1 - y[train_idx].mean()) / max(y[train_idx].mean(), 1e-6)), device=dev
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(hp["epochs"]):
        model.train()
        opt.zero_grad()
        # models that read no edge only need the labelled rows during training
        out = model(xs[tr], ei) if name in ("lr", "mlp") else model(xs, ei)[tr]
        loss = loss_fn(out, yt[tr])
        loss.backward()
        opt.step()
    model.eval()
    ei_eval = (
        ei
        if eval_edge_index is None
        else torch.from_numpy(eval_edge_index.astype(np.int64)).to(dev)
    )
    with torch.no_grad():
        return model(xs, ei_eval).cpu().numpy()


def label_propagation(
    y: np.ndarray, edge_index: np.ndarray, train_idx: np.ndarray, n: int, layers=50, alpha=0.9
) -> np.ndarray:
    """Spread the training labels along the links: no features, no parameters.
    Each node's score is a weighted average of its neighbours' scores, with the known
    labels held in place. Nodes with no path to a labelled node get the training rate."""
    import torch
    from torch_geometric.nn import LabelPropagation

    ei = torch.from_numpy(edge_index.astype(np.int64))
    out = torch.zeros(n, 2)
    out[train_idx, y[train_idx].astype(int)] = 1.0
    mask = torch.zeros(n, dtype=torch.bool)
    mask[torch.from_numpy(np.asarray(train_idx))] = True
    soft = LabelPropagation(num_layers=layers, alpha=alpha)(out, ei, mask=mask)
    score = soft[:, 1] - soft[:, 0]
    rate = float(y[train_idx].mean())
    reached = soft.sum(dim=1) > 1e-9
    score = torch.where(reached, score, torch.tensor(2 * rate - 1))
    return score.numpy()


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
