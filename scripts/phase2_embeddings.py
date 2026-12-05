"""Phase 2: the five embedding methods, under the honest / leaky / random conditions.

Conditions (matched, as in the team plan):
  honest  safe graph + safe diagnosis vectors
  leaky   leaky graph + leaky diagnosis vectors
  random  degree-preserving random rewiring of the safe graph + safe vectors

Representations (each a block of numbers per stay):
  dx_svd     reference: TF-IDF + SVD of the stay's own diagnoses (no graph)
  ont_svd    CLMBR-style ontology expansion, then the same TF-IDF + SVD
  deepwalk   unbiased random walks + skip-gram (node2vec with p = q = 1)
  node2vec   biased walks (p, q from the command line; default 4, 0.25)
  clmbr      Stanford's pretrained fingerprint (data/clmbr), same in every condition
  spectral   Laplacian eigenvectors of the largest connected component
  sgc        S^2 X, the diagnosis SVD smoothed over the graph (no learned weights)

Quality check, not the final result: logistic regression on each block alone,
scored by AUROC on the validation folds of the patient-level 5-fold split.
The held-out test set is NOT touched here.

Every block is also saved under data/embeddings/<task>/<condition>/<method>.npz
(local only, see data/README.md), together with the stay order and the
patient-level splits, so later phases load them instead of recomputing.

Output: aggregate numbers only (one row per task / condition / method).
Run: uv run python scripts/phase2_embeddings.py OUT.csv [P Q]   (node2vec p, q)
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ehrgraph.data.derived import save_block, save_nodes
from ehrgraph.eval.splits import make_splits
from ehrgraph.gnn.extra_blocks import load_ancestors, ontology_block, sgc_block, spectral_block
from ehrgraph.gnn.node_features import clmbr_block, node2vec_block, tfidf_svd_block
from ehrgraph.netstats.task_analysis import task_graphs_from_labels
from ehrgraph.project import setup

TASKS = ["guo_los", "new_hypertension"]
CONDITIONS = {  # name -> (graph, diagnosis-vector source)
    "honest": ("safe", "safe"),
    "leaky": ("leaky", "leaky"),
    "random": ("null", "safe"),
}
N2V = {"num_walks": 10, "walk_length": 30, "window": 1, "dim": 64}
P, Q = 4.0, 0.25  # node2vec; overridden from the command line


def fold_auroc(x: np.ndarray, y: np.ndarray, splits) -> tuple[float, float]:
    scores = []
    for tr, va in splits.folds:
        sc = StandardScaler().fit(x[tr])
        clf = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(x[tr]), y[tr])
        scores.append(roc_auc_score(y[va], clf.predict_proba(sc.transform(x[va]))[:, 1]))
    return float(np.mean(scores)), float(np.std(scores, ddof=1))


def run_task(p, db, task: str) -> list[dict]:
    df = p.labels(task)
    df = df[df["patient_id"].isin(set(db))].reset_index(drop=True)
    tg = task_graphs_from_labels(db, df, task, clmbr_path=p.clmbr_path, n_null=1, k=10)
    nodes = tg.nodes
    y = np.array([tg.labels[n] for n in nodes])
    splits = make_splits(nodes, y, seed=0)
    out_dir = p.embeddings_dir(task)
    save_nodes(out_dir, nodes)
    sp_path = p.splits_path(task)
    sp_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        sp_path,
        test=splits.test,
        **{f"train{k}": tr for k, (tr, _) in enumerate(splits.folds)},
        **{f"val{k}": va for k, (_, va) in enumerate(splits.folds)},
    )
    ids = {
        int(c.split("/")[1])
        for src in ("safe", "leaky")
        for c in tg.vectors[src][1]
        if c.startswith("OMOP/")
    }
    anc = load_ancestors(p.data, ids, max_depth=3)
    print(
        f"[{task}] {len(nodes)} stays, {len(ids)} concepts, prevalence {y.mean():.3f}", flush=True
    )

    rows = []
    for cond, (graph, source) in CONDITIONS.items():
        g = tg.graphs[graph]
        matrix, codes = tg.vectors[source]
        dx = tfidf_svd_block(matrix, codes, 64, 0)
        ont = ontology_block(matrix, codes, anc, dim=64)
        blocks = {
            "dx_svd": dx,
            "ont_svd": ont,
            "deepwalk": node2vec_block(g, nodes, p=1.0, q=1.0, seed=0, name="deepwalk", **N2V),
            "node2vec": node2vec_block(g, nodes, p=P, q=Q, seed=0, name="node2vec", **N2V),
            "spectral": spectral_block(g, nodes, dim=32),
            "sgc": sgc_block(g, nodes, dx.values, hops=2),
        }
        cl = clmbr_block(tg)
        if cl is not None:
            blocks["clmbr"] = cl
        for name, b in blocks.items():
            save_block(out_dir, cond, b)
            t0 = time.time()
            mean, sd = fold_auroc(b.values, y, splits)
            extra = {}
            if name == "ont_svd":
                extra = {
                    "cols_before": b.meta["n_columns_before"],
                    "cols_after": b.meta["n_columns_after"],
                }
            if name == "spectral":
                extra = {"outside_lcc": b.meta["outside_lcc"]}
            rows.append(
                {
                    "task": task,
                    "condition": cond,
                    "method": name,
                    "auroc_mean": mean,
                    "auroc_sd": sd,
                    "dim": b.values.shape[1],
                    **extra,
                }
            )
            print(
                f"  {cond:7s} {name:9s} auroc {mean:.3f} ± {sd:.3f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
    return rows


def main() -> None:
    global P, Q
    out = sys.argv[1]
    if len(sys.argv) > 3:
        P, Q = float(sys.argv[2]), float(sys.argv[3])
    p = setup()
    db = p.diagnoses
    rows = [r for t in TASKS for r in run_task(p, db, t)]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
