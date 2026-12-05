"""Pilot: does inflation grow with how much future the graph is allowed to see?

For each task and each leak window (0 days = the safe graph, ..., None = the
full record = the existing "leaky" graph) this builds the primary
similarity graph and records:

  model-free (no outcome model):
    edge_jaccard_vs_safe      how much of the safe graph survives
    homophily / _excl_same    class-insensitive homophily, with and without
                              links between two stays of the same patient
    top_code_gap              the largest positive-minus-negative prevalence
                              gap of any single code in the vectors

  two cheap predictors, to read inflation off without training a GNN:
    auroc_graph_vote          each stay is scored by the mean outcome of its
                              graph neighbours (same-patient neighbours
                              excluded). Uses the graph's edges, and its
                              neighbours' outcomes, nothing else.
    auroc_features            logistic regression on a 64-d TF-IDF SVD of the
                              stay's own vector, 5-fold, split by patient.

The two AUROCs separate the two routes: the graph route (edges) and the
feature route (the node's own record).

Output: one row per (task, window), aggregate numbers only (never per
patient), printed and written to the path given as the first argument.
Run:  uv run python scripts/pilot_leak_dose_response.py OUT.csv [task ...]
"""

from __future__ import annotations

import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from ehrgraph.graphs.similarity import build_similarity_graph
from ehrgraph.graphs.vectorize import build_node_vectors
from ehrgraph.netstats.homophily import class_insensitive_homophily
from ehrgraph.netstats.task_analysis import code_outcome_gaps
from ehrgraph.project import setup

WINDOWS = [0, 30, 90, 365, None]  # None = the full record
TASKS = ["guo_los", "new_hypertension"]


def graph_vote_auroc(graph: nx.Graph, nodes: list, y: np.ndarray) -> tuple[float, float]:
    """AUROC of 'mean outcome of my neighbours', ignoring neighbours that are
    the same patient. Nodes left with no usable neighbour get the base rate
    (so they carry no signal). Returns (auroc, share of nodes with a score)."""
    label = dict(zip(nodes, y, strict=True))
    base = float(y.mean())
    scores, scored = [], 0
    for n in nodes:
        nb = [m for m in graph.neighbors(n) if m[0] != n[0]]
        if nb:
            scored += 1
            scores.append(float(np.mean([label[m] for m in nb])))
        else:
            scores.append(base)
    return float(roc_auc_score(y, scores)), scored / len(nodes)


def feature_auroc(matrix: sp.spmatrix, nodes: list, y: np.ndarray, seed: int = 0) -> float:
    tfidf = TfidfTransformer().fit_transform(sp.csr_matrix(matrix))
    dim = min(64, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
    z = TruncatedSVD(n_components=dim, random_state=seed).fit_transform(tfidf)
    groups = np.array([n[0] for n in nodes])
    pred = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(z, y, groups):
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(z[tr], y[tr])
        pred[te] = clf.predict_proba(z[te])[:, 1]
    return float(roc_auc_score(y, pred))


def run_task(p, db, task: str) -> list[dict]:
    labels_df = p.labels(task)
    labels_df = labels_df[labels_df["patient_id"].isin(set(db))].reset_index(drop=True)
    nodes = list(zip(labels_df["patient_id"], labels_df["prediction_time"], strict=True))
    y = labels_df["value"].astype(int).to_numpy()
    label = dict(zip(nodes, y, strict=True))
    print(f"[{task}] {len(nodes)} stays, prevalence {y.mean():.3f}", flush=True)

    rows, safe_edges = [], None
    for w in WINDOWS:
        t0 = time.time()
        if w is None:
            matrix, _, codes = build_node_vectors(db, nodes, table="condition", censor=False)
        else:
            matrix, _, codes = build_node_vectors(
                db, nodes, table="condition", censor=True, leak_days=w
            )
        g = build_similarity_graph(matrix, nodes, k=10)
        edges = {frozenset(e) for e in g.edges()}
        if w == 0:
            safe_edges = edges
        same = [(u, v) for u, v in g.edges() if u[0] == v[0]]
        g_no_same = g.copy()
        g_no_same.remove_edges_from(same)
        gaps = code_outcome_gaps(matrix, codes, y)
        vote, coverage = graph_vote_auroc(g, nodes, y)
        row = {
            "task": task,
            "leak_days": "all" if w is None else w,
            "n_nodes": len(nodes),
            "n_edges": g.number_of_edges(),
            "same_patient_edge_frac": len(same) / max(g.number_of_edges(), 1),
            "edge_jaccard_vs_safe": len(edges & safe_edges) / len(edges | safe_edges),
            "homophily": class_insensitive_homophily(g, label)["class_insensitive_homophily"],
            "homophily_excl_same": class_insensitive_homophily(g_no_same, label)[
                "class_insensitive_homophily"
            ],
            "top_code_gap": float(gaps["gap"].iloc[0]),
            "top_code": gaps["code"].iloc[0],
            "auroc_graph_vote": vote,
            "vote_coverage": coverage,
            "auroc_features": feature_auroc(matrix, nodes, y),
        }
        rows.append(row)
        print(
            f"  window={row['leak_days']!s:>4}  edges={row['n_edges']:>6}  "
            f"jaccard={row['edge_jaccard_vs_safe']:.2f}  h_excl={row['homophily_excl_same']:.3f}  "
            f"gap={row['top_code_gap']:.2f}  vote={vote:.3f}  feat={row['auroc_features']:.3f}  "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    return rows


def main() -> None:
    out = sys.argv[1]
    tasks = sys.argv[2:] or TASKS
    p = setup()
    db = p.diagnoses
    rows = [r for t in tasks for r in run_task(p, db, t)]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
