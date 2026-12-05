"""One seed of the Phase 4 development grid, from the saved files.

Seed s changes: the development-fold assignment (test set fixed, test_seed=0),
the node2vec / DeepWalk walks and embeddings, and the GNN initialisation.
Writes per-fold AUROC / AUPRC / F1 for every (task, condition, embedding, model)
cell. The held-out test set is not touched.

Run: uv run python -u scripts/seeded_run.py SEED OUT.csv [THREADS]
"""

from __future__ import annotations

import sys
import time

import pandas as pd

from ehrgraph.eval.splits import make_splits
from ehrgraph.gnn.experiment import load_bundle, reseed_walk_blocks
from ehrgraph.gnn.models import ARCHITECTURES
from ehrgraph.gnn.train import run_cell
from ehrgraph.project import setup

TASKS = ["guo_los", "new_hypertension"]


def main() -> None:
    seed, out = int(sys.argv[1]), sys.argv[2]
    if len(sys.argv) > 3:
        import torch

        torch.set_num_threads(int(sys.argv[3]))
    p = setup()
    rows = []
    for task in TASKS:
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        b = load_bundle(p, task, labels)
        blocks = reseed_walk_blocks(b, seed)
        sp = make_splits(b["nodes"], b["y"], seed=seed, test_seed=0)
        print(f"[seed {seed}] {task}: {len(b['nodes'])} stays", flush=True)
        for cond, cblocks in blocks.items():
            for method, block in cblocks.items():
                for model in ARCHITECTURES:
                    t0 = time.time()
                    res = run_cell(model, block.values, b["y"], b["edges"][cond], sp.folds, seed)
                    key = {"seed": seed, "task": task, "condition": cond, "embedding": method}
                    rows += [key | {"model": model} | r for r in res]
                    print(
                        f"  {cond:7s} {method:9s} {model:5s} "
                        f"auroc {pd.DataFrame(res).auroc.mean():.3f} ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
                pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
