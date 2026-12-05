"""Tune each model's hyperparameters ONCE, on the honest network, at full labels.

Scored only on the development folds' validation stays (seed 0); the held-out test
patients are not touched. The best configuration per model is picked by mean
validation AUROC pooled over both tasks and both inputs, then frozen and used for
every network, label budget and seed (docs/project2-analysis-plan.md). Nothing is
tuned per condition, so no condition gets an advantage from better tuning.

Run: uv run python -u scripts/phase7_tune.py MODEL OUT.csv [THREADS]
MODEL is one of lr, sgc, mlp, gcn, sage, gat. Several can be run side by side.
"""

from __future__ import annotations

import itertools
import sys
import time

import pandas as pd

from ehrgraph.eval.splits import make_splits
from ehrgraph.gnn.experiment import features, load_bundle
from ehrgraph.gnn.train import fit_predict, metrics
from ehrgraph.project import setup

TASKS = ["guo_los", "new_hypertension"]
INPUTS = ["clmbr64", "dx_svd"]

#: epochs stay at 150 and are not tuned: no early stopping, so no validation labels
#: decide when to stop inside a fold.
GRIDS = {
    "lr": {"lr": [1e-3, 1e-2], "weight_decay": [0.0, 5e-4, 5e-3, 5e-2]},
    "sgc": {"lr": [1e-3, 1e-2], "weight_decay": [0.0, 5e-4, 5e-3, 5e-2]},
    **{
        m: {
            "hidden": [32, 64],
            "dropout": [0.2, 0.5],
            "lr": [1e-3, 1e-2],
            "weight_decay": [0.0, 5e-4],
        }
        for m in ("mlp", "gcn", "sage")
    },
    # GAT is about three times slower per training than the others, so its grid is
    # halved: hidden size is fixed at 64 (the others search 32 and 64).
    "gat": {"hidden": [64], "dropout": [0.2, 0.5], "lr": [1e-3, 1e-2], "weight_decay": [0.0, 5e-4]},
}


def configs(model: str) -> list[dict]:
    grid = GRIDS[model]
    return [dict(zip(grid, v, strict=True)) for v in itertools.product(*grid.values())]


def main() -> None:
    model, out = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3:
        import torch

        torch.set_num_threads(int(sys.argv[3]))
    p = setup()
    rows = []
    for task in TASKS:
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        b = load_bundle(p, task, labels)
        sp = make_splits(b["nodes"], b["y"], seed=0, test_seed=0)
        for emb in INPUTS:
            x = features(b["blocks"]["honest"], emb)
            if x is None:
                continue
            for hp in configs(model):
                t0 = time.time()
                for fold, (tr, va) in enumerate(sp.folds):
                    s = fit_predict(model, x, b["y"], b["edges"]["honest"], tr, 0, hp=hp)
                    m = metrics(b["y"][va], s[va], float(b["y"][tr].mean()))
                    rows.append(
                        {"model": model, "task": task, "input": emb, **hp, "fold": fold, **m}
                    )
                print(f"{task:17s} {emb:8s} {hp} ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
