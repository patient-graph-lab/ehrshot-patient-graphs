"""The three Phase-2 representations that node_features.py does not have.

The team plan asks for five embedding methods. node_features.py (Ean) has
node2vec (and, at p = q = 1, DeepWalk / unbiased random walks). This file adds:

  spectral_block    Laplacian eigenvectors of the similarity graph
  sgc_block         Simple Graph Convolution: S^K X, no learned weights
  ontology_expand   CLMBR-style hierarchical expansion: each diagnosis also
                    switches on its ancestors in the OMOP concept hierarchy, so
                    a rare leaf code shares columns with its common relatives

Each returns a `FeatureBlock` (or a matrix) in the same conventions as
node_features.py, so it drops into `assemble` and `build_pyg_data` unchanged.
Like the other graph-based blocks, spectral and SGC are only comparable within
one graph: never compare an embedding of the safe graph with one of the leaky
graph. Ontology expansion uses no graph at all; it inherits leakage only from
whichever diagnosis vectors (safe or leaky) it is fed.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from ehrgraph.gnn.node_features import FeatureBlock, tfidf_svd_block


def _adjacency_matrix(graph: nx.Graph, nodes: list, weighted: bool = False) -> sp.csr_matrix:
    idx = {n: i for i, n in enumerate(nodes)}
    rows, cols, vals = [], [], []
    for u, v, d in graph.edges(data=True):
        if u == v:
            continue
        w = float(d.get("weight", 1.0)) if weighted else 1.0
        i, j = idx[u], idx[v]
        rows += [i, j]
        cols += [j, i]
        vals += [w, w]
    n = len(nodes)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def _sym_normalize(a: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(deg)
    nz = deg > 0
    inv[nz] = deg[nz] ** -0.5
    d = sp.diags(inv)
    return (d @ a @ d).tocsr()


# ------------------------------------------------------------------ spectral


def spectral_block(
    graph: nx.Graph, nodes: list, dim: int = 32, weighted: bool = False, seed: int = 0
) -> FeatureBlock:
    """Laplacian eigenmaps: the eigenvectors of the normalised Laplacian
    L = I - D^-1/2 A D^-1/2 with the smallest eigenvalues, the lecture's global
    'spectral embedding'.

    Computed on the LARGEST CONNECTED COMPONENT only. A disconnected graph has
    one trivial eigenvector per component (all-constant on that piece), which
    would waste the dimensions on 'which piece am I in'. Nodes outside the
    largest component (isolated stays and small islands) get zeros and a
    `spec_outside_lcc` flag, the same treatment node2vec gives isolates. The
    trivial first eigenvector is dropped. Signs are arbitrary, so use the
    columns only through models that do not care (linear models, GNN inputs
    after standardisation)."""
    n = len(nodes)
    a = _adjacency_matrix(graph, nodes, weighted)
    comps = sp.csgraph.connected_components(a, directed=False)[1]
    sizes = np.bincount(comps)
    lcc = np.flatnonzero(comps == sizes.argmax())
    out = np.zeros((n, dim + 1), dtype=np.float32)
    out[:, dim] = 1.0
    k = min(dim + 1, len(lcc) - 2)
    eigvals = np.array([])
    if k >= 2:
        s = _sym_normalize(a[lcc][:, lcc])
        rng = np.random.default_rng(seed)
        # largest eigenvalues of S = smallest of L = I - S
        vals, vecs = eigsh(s, k=k, which="LA", v0=rng.standard_normal(len(lcc)))
        order = np.argsort(-vals)
        vals, vecs = vals[order], vecs[:, order]
        take = min(dim, k - 1)
        out[np.ix_(lcc, range(take))] = vecs[:, 1 : 1 + take]  # drop the trivial one
        out[lcc, dim] = 0.0
        eigvals = 1.0 - vals[1 : 1 + take]
    return FeatureBlock(
        "spec",
        out,
        [f"spec_{i}" for i in range(dim)] + ["spec_outside_lcc"],
        meta={
            "lcc_nodes": int(len(lcc)),
            "outside_lcc": int(n - len(lcc)),
            "laplacian_eigenvalues": eigvals,
        },
    )


# ----------------------------------------------------------------------- SGC


def sgc_block(
    graph: nx.Graph, nodes: list, x: np.ndarray, hops: int = 2, weighted: bool = False
) -> FeatureBlock:
    """Simple Graph Convolution (Wu et al. 2019): S^K X with the renormalised
    adjacency S = D~^-1/2 (A + I) D~^-1/2. No learned weights and no
    non-linearity: a fixed low-pass filter that smooths each stay's features
    over its K-hop neighbourhood. `x` is the node features to smooth, usually
    the diagnosis SVD block's values. Isolated stays keep their own features
    (the self-loop makes S = 1 for them)."""
    n = len(nodes)
    if x.shape[0] != n:
        raise ValueError("x must have one row per node")
    a = _adjacency_matrix(graph, nodes, weighted) + sp.identity(n, format="csr")
    s = _sym_normalize(a)
    z = np.asarray(x, dtype=np.float64)
    for _ in range(hops):
        z = s @ z
    cols = [f"sgc{hops}_{i}" for i in range(z.shape[1])]
    return FeatureBlock("sgc", z.astype(np.float32), cols, meta={"hops": hops})


# ------------------------------------------------------------------ ontology


def load_ancestors(
    omop_root: Path, concept_ids: set[int], max_depth: int = 3, chunksize: int = 10_000_000
) -> dict[int, set[int]]:
    """For each concept, its ancestors up to `max_depth` steps up the OMOP
    hierarchy (excluding itself), from concept_ancestor.csv. Reads the big
    table in chunks keeping only rows for the requested descendants."""
    out: dict[int, set[int]] = {c: set() for c in concept_ids}
    for chunk in pd.read_csv(
        Path(omop_root) / "concept_ancestor.csv",
        usecols=["ancestor_concept_id", "descendant_concept_id", "min_levels_of_separation"],
        chunksize=chunksize,
    ):
        hit = chunk[
            chunk["descendant_concept_id"].isin(concept_ids)
            & chunk["min_levels_of_separation"].between(1, max_depth)
        ]
        for anc, desc in zip(hit["ancestor_concept_id"], hit["descendant_concept_id"], strict=True):
            out[int(desc)].add(int(anc))
    return out


def _concept_id(code: str) -> int | None:
    prefix, _, rest = code.partition("/")
    return int(rest) if prefix == "OMOP" and rest.isdigit() else None


def ontology_expand(
    matrix: sp.spmatrix,
    codes: list,
    ancestors: dict[int, set[int]],
    max_share: float = 0.5,
) -> tuple[sp.csr_matrix, list]:
    """Hierarchical expansion (the CLMBR-style multi-hot). Every node's
    diagnoses stay switched on, and each also switches on its ancestors, so two
    stays with different rare leaf codes under the same parent now share a
    column. Binary output.

    Ancestor columns present in more than `max_share` of the nodes are
    dropped: near the root of the hierarchy ('Disease', 'Clinical finding')
    they are on for almost everyone and carry nothing. Original columns are
    always kept. Returns (matrix, codes) with the new columns appended."""
    m = sp.csr_matrix(matrix).astype(np.float64)
    m.data[:] = 1.0
    n_old = len(codes)
    column = {c: j for j, c in enumerate(codes)}  # existing columns, by code
    all_codes = list(codes)
    rows, cols = [], []
    for j, code in enumerate(codes):
        cid = _concept_id(code)
        for anc in sorted(ancestors.get(cid, ())) if cid is not None else ():
            name = f"OMOP/{anc}"
            if name not in column:  # an ancestor no stay has directly: new column
                column[name] = len(all_codes)
                all_codes.append(name)
            if column[name] != j:
                rows.append(j)
                cols.append(column[name])
    p = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_old, len(all_codes)))
    padded = sp.hstack([m, sp.csr_matrix((m.shape[0], len(all_codes) - n_old))]).tocsr()
    out = ((padded + m @ p) > 0).astype(np.float64).tocsr()
    share = np.asarray(out.mean(axis=0)).ravel()
    keep = [j for j in range(out.shape[1]) if j < n_old or share[j] <= max_share]
    return out[:, keep].tocsr(), [all_codes[j] for j in keep]


def ontology_block(
    matrix: sp.spmatrix,
    codes: list,
    ancestors: dict[int, set[int]],
    dim: int = 64,
    max_share: float = 0.5,
    seed: int = 0,
) -> FeatureBlock:
    """The expanded multi-hot vectors, TF-IDF weighted and reduced by SVD to
    `dim` numbers, the same final encoder as the plain `dx_svd` block, so any
    difference between the two comes from the ontology expansion alone."""
    expanded, new_codes = ontology_expand(matrix, codes, ancestors, max_share)
    block = tfidf_svd_block(expanded, new_codes, dim, seed, name="ont_svd")
    block.meta["n_columns_before"] = len(codes)
    block.meta["n_columns_after"] = len(new_codes)
    return block
