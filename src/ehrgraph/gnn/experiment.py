"""Shared loading for the seeded and final-test runs.

A "task bundle" is everything Phase 4 needs for one task, read back from the
saved files under data/ (nothing is rebuilt from the tables):

  nodes, y        stays and outcomes, in the saved order
  edges[cond]     (2, E) edge_index for honest / leaky / random
  blocks[cond]    {method: FeatureBlock} for that condition

Seed handling: the splits, the node2vec / DeepWalk walks and the GNN
initialisation depend on the seed. The diagnosis SVD, ontology SVD, SGC and
spectral blocks are near-deterministic and the CLMBR block is fixed, so they
are read as saved (seed 0).
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from ehrgraph.data.derived import graph_path, list_blocks, load_block, load_graph, load_nodes
from ehrgraph.gnn.node_features import node2vec_block

GRAPH_OF = {"honest": "safe", "leaky": "leaky", "random": "null"}
N2V = {"num_walks": 10, "walk_length": 30, "window": 1, "dim": 64}
#: (name, p, q): node2vec with the label-free pick; DeepWalk is p = q = 1.
WALKS = (("node2vec", 4.0, 1.0), ("deepwalk", 1.0, 1.0))


def load_bundle(p, task: str, labels_by_node) -> dict:
    emb = p.embeddings_dir(task)
    nodes = load_nodes(emb)
    y = np.array([int(labels_by_node.loc[n]) for n in nodes])
    edges, blocks, nx_graphs = {}, {}, {}
    for cond, graph in GRAPH_OF.items():
        e = load_graph(graph_path(p.home, task, graph))
        edges[cond] = np.vstack([e["src"], e["dst"]])
        blocks[cond] = {m: load_block(emb, cond, m) for m in list_blocks(emb)[cond]}
        nx_graphs[cond] = (e["src"], e["dst"])
    return {"nodes": nodes, "y": y, "edges": edges, "blocks": blocks, "raw_edges": nx_graphs}


def reseed_walk_blocks(bundle: dict, seed: int) -> dict:
    """Blocks for one seed: copies of the saved ones with node2vec and DeepWalk
    retrained from the saved graphs using `seed`."""
    nodes = bundle["nodes"]
    out = {}
    for cond, blocks in bundle["blocks"].items():
        src, dst = bundle["raw_edges"][cond]
        g = nx.Graph()
        g.add_nodes_from(nodes)
        g.add_edges_from((nodes[a], nodes[b]) for a, b in zip(src, dst, strict=True))
        new = dict(blocks)
        for name, p_, q_ in WALKS:
            new[name] = node2vec_block(g, nodes, p=p_, q=q_, seed=seed, name=name, **N2V)
        out[cond] = new
    return out


CLMBR_DIM = 64


def features(cblocks: dict, emb: str):
    """The input matrix for one feature set; None if the block is not saved.
    `clmbr64` is CLMBR cut to 64 numbers by PCA over all stays (no labels), as wide as the
    diagnosis summary; the full 769 numbers make one GCN training take over a minute."""
    if emb != "clmbr64":
        return cblocks[emb].values if emb in cblocks else None
    if "clmbr" not in cblocks:
        return None
    from sklearn.decomposition import PCA

    return PCA(CLMBR_DIM, random_state=0).fit_transform(cblocks["clmbr"].values).astype("float32")
