"""Phase 4: five predictors x every saved embedding x honest / leaky / random.

Reads what Phase 2 saved under data/ (nodes, splits, embeddings), builds and
saves the three similarity graphs on first use (data/graphs/), and for every
cell trains on each fold's training stays and scores its validation stays.
The held-out test set is not touched.

Cell = (task, condition, embedding, model). OUT.csv holds mean and sd over the
5 patient-level folds of AUROC, AUPRC and F1; OUT_folds.csv holds the per-fold
values (same folds in every cell, so differences can be paired).
Aggregate numbers only.

Run: uv run python -u scripts/phase4_models.py OUT.csv [method ...]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ehrgraph.data.derived import (
    graph_path,
    list_blocks,
    load_block,
    load_graph,
    load_nodes,
    save_graph,
)
from ehrgraph.gnn.models import ARCHITECTURES
from ehrgraph.gnn.train import run_cell
from ehrgraph.netstats.task_analysis import task_graphs_from_labels
from ehrgraph.project import setup

TASKS = ["guo_los", "new_hypertension"]
GRAPH_OF = {"honest": "safe", "leaky": "leaky", "random": "null"}


def ensure_graphs(p, db, task: str, nodes: list) -> None:
    if all(graph_path(p.home, task, g).exists() for g in GRAPH_OF.values()):
        return
    df = p.labels(task)
    df = df[df["patient_id"].isin(set(db))].reset_index(drop=True)
    tg = task_graphs_from_labels(db, df, task, clmbr_path=None, n_null=1, k=10)
    if list(tg.nodes) != list(nodes):
        raise RuntimeError(f"{task}: rebuilt stay order differs from the saved embeddings")
    for g in GRAPH_OF.values():
        save_graph(graph_path(p.home, task, g), tg.graphs[g], tg.nodes)


def load_splits(p, task: str):
    z = np.load(p.splits_path(task))
    k = len([f for f in z.files if f.startswith("train")])
    return [(z[f"train{i}"], z[f"val{i}"]) for i in range(k)]


def labels_for(p, db, task: str, nodes: list) -> np.ndarray:
    df = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
    return np.array([int(df.loc[n]) for n in nodes])


def main() -> None:
    out = sys.argv[1]
    only = set(sys.argv[2:])
    p = setup()
    db = p.diagnoses
    rows, fold_rows = [], []
    folds_out = out.replace(".csv", "_folds.csv")
    for task in TASKS:
        emb = p.embeddings_dir(task)
        nodes = load_nodes(emb)
        y = labels_for(p, db, task, nodes)
        folds = load_splits(p, task)
        ensure_graphs(p, db, task, nodes)
        avail = list_blocks(emb)
        print(
            f"[{task}] {len(nodes)} stays, {len(folds)} folds, blocks {avail['honest']}", flush=True
        )
        for cond, graph in GRAPH_OF.items():
            edges = load_graph(graph_path(p.home, task, graph))
            ei = np.vstack([edges["src"], edges["dst"]])
            for method in avail[cond]:
                if only and method not in only:
                    continue
                x = load_block(emb, cond, method).values
                for model in ARCHITECTURES:
                    t0 = time.time()
                    res = pd.DataFrame(run_cell(model, x, y, ei, folds))
                    row = {"task": task, "condition": cond, "embedding": method, "model": model}
                    fold_rows += [row | r for r in res.to_dict("records")]
                    for m in ("auroc", "auprc", "f1"):
                        row[f"{m}_mean"] = res[m].mean()
                        row[f"{m}_sd"] = res[m].std(ddof=1)
                    rows.append(row)
                    print(
                        f"  {cond:7s} {method:9s} {model:5s} auroc {row['auroc_mean']:.3f} "
                        f"auprc {row['auprc_mean']:.3f} f1 {row['f1_mean']:.3f} "
                        f"({time.time() - t0:.0f}s)",
                        flush=True,
                    )
                pd.DataFrame(rows).to_csv(out, index=False)
                pd.DataFrame(fold_rows).to_csv(folds_out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(fold_rows).to_csv(folds_out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
