"""Rewrite the saved node2vec blocks with new p and q, from the saved graphs.

Uses data/graphs/ and data/embeddings/ (no tables, no graph rebuild). DeepWalk
(p = q = 1) is a separate block and is left alone.
Run: uv run python scripts/refresh_node2vec.py P Q
"""

import sys

import networkx as nx

from ehrgraph.data.derived import graph_path, load_graph, load_nodes, save_block
from ehrgraph.gnn.node_features import node2vec_block
from ehrgraph.project import setup

N2V = {"num_walks": 10, "walk_length": 30, "window": 1, "dim": 64}
GRAPH_OF = {"honest": "safe", "leaky": "leaky", "random": "null"}

if __name__ == "__main__":
    p_, q_ = float(sys.argv[1]), float(sys.argv[2])
    p = setup()
    for task in ("guo_los", "new_hypertension"):
        emb = p.embeddings_dir(task)
        nodes = load_nodes(emb)
        for cond, graph in GRAPH_OF.items():
            e = load_graph(graph_path(p.home, task, graph))
            g = nx.Graph()
            g.add_nodes_from(nodes)
            g.add_edges_from((nodes[a], nodes[b]) for a, b in zip(e["src"], e["dst"], strict=True))
            b = node2vec_block(g, nodes, p=p_, q=q_, seed=0, name="node2vec", **N2V)
            save_block(emb, cond, b)
            print(task, cond, "node2vec", p_, q_, b.values.shape, flush=True)
