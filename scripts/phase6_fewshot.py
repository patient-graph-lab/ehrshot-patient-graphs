"""One seed of the few-shot grid, from the saved files (nothing is rebuilt).

For each task, graph condition (honest / cheating / random), feature set
(CLMBR, diagnosis SVD) and model (logistic regression, MLP, SGC, GCN, GraphSAGE)
this trains on k labelled stays per class and scores the development folds'
validation nodes. The held-out test set is not touched.

Models that never read an edge (logistic regression, MLP) on CLMBR give the same
answer under every graph, so they run once and are written with condition "none".

Run: uv run python -u scripts/phase6_fewshot.py SEED OUT.csv [THREADS] [BUDGETS]
BUDGETS is a comma list, default 5,10,20,50; use 0 for the full-label reference.
"""

from __future__ import annotations

import sys
import time

import pandas as pd

from ehrgraph.eval.splits import make_splits
from ehrgraph.gnn.experiment import load_bundle
from ehrgraph.gnn.fewshot import BUDGETS, run_fewshot
from ehrgraph.project import setup

TASKS = ["guo_los", "new_hypertension"]
EMBEDDINGS = ["clmbr", "dx_svd"]
MODELS = ["lr", "mlp", "sgc", "gcn", "sage"]
NO_EDGES = {"lr", "mlp"}


def main() -> None:
    seed, out = int(sys.argv[1]), sys.argv[2]
    if len(sys.argv) > 3:
        import torch

        torch.set_num_threads(int(sys.argv[3]))
    budgets = tuple(int(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else BUDGETS
    p = setup()
    rows = []
    for task in TASKS:
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        b = load_bundle(p, task, labels)
        sp = make_splits(b["nodes"], b["y"], seed=seed, test_seed=0)
        print(f"[seed {seed}] {task}: {len(b['nodes'])} stays", flush=True)
        for cond, cblocks in b["blocks"].items():
            for emb in EMBEDDINGS:
                if emb not in cblocks:
                    continue
                for model in MODELS:
                    if model in NO_EDGES and emb == "clmbr" and cond != "honest":
                        continue  # identical to the honest run: no edges, same features
                    shown = "none" if (model in NO_EDGES and emb == "clmbr") else cond
                    t0 = time.time()
                    for k in budgets:
                        res = run_fewshot(
                            model, cblocks[emb].values, b["y"], b["edges"][cond], sp.folds, k, seed
                        )
                        key = {"seed": seed, "task": task, "condition": shown, "embedding": emb}
                        rows += [key | {"model": model, "k": k} | r for r in res]
                    print(f"  {shown:7s} {emb:7s} {model:5s} ({time.time() - t0:.0f}s)", flush=True)
                    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
