"""Build a set of graph variants per task and record what each one looks like.

For the homophily-versus-benefit analysis (the original guide's item 12): a
claimed relationship between two continuous quantities needs many points, not
three. Each variant changes how the patient network is built; the stays, labels
and inputs stay the same, so only the links differ.

  sparsification   k nearest neighbours (5, 10, 20, 50), mutual or union
  vectorisation    binary / count / count-normalised weights, per patient or per visit

Each variant is built for the honest and cheating diagnoses, and the random
network is the honest one rewired (degree-preserving). Links are saved as integer
positions (no patient ids) under data/graphs/variants/ and summary numbers go to
results/phase8/variant_descriptors_<task>.csv (aggregate only).

Run: uv run python -u scripts/phase8_variants.py [TASK ...]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ehrgraph.data.derived import load_nodes, save_graph
from ehrgraph.graphs.null_model import build_null_graph
from ehrgraph.graphs.similarity import build_similarity_graph
from ehrgraph.graphs.vectorize import build_node_vectors
from ehrgraph.netstats.homophily import class_insensitive_homophily
from ehrgraph.project import setup

TASKS = ["guo_los", "new_hypertension"]

#: name -> (weighting, dedup, k, mutual). The primary construction is k10_mutual.
VARIANTS = {
    "k10_mutual": ("binary", "per_patient", 10, True),
    "k5_mutual": ("binary", "per_patient", 5, True),
    "k20_mutual": ("binary", "per_patient", 20, True),
    "k50_mutual": ("binary", "per_patient", 50, True),
    "k5_union": ("binary", "per_patient", 5, False),
    "k10_union": ("binary", "per_patient", 10, False),
    "k20_union": ("binary", "per_patient", 20, False),
    "k50_union": ("binary", "per_patient", 50, False),
    "count_k10_mutual": ("count", "per_patient", 10, True),
    "countnorm_k10_mutual": ("count_normalized", "per_patient", 10, True),
    "pervisit_k10_mutual": ("binary", "per_visit", 10, True),
}


def main() -> None:
    p = setup()
    out_dir = p.root / "results" / "phase8"
    out_dir.mkdir(parents=True, exist_ok=True)
    db = p.diagnoses
    rows = []
    for task in sys.argv[1:] or TASKS:
        nodes = load_nodes(p.embeddings_dir(task))
        labels_df = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        labels = {n: int(labels_df.loc[n]) for n in nodes}
        cache: dict = {}
        for name, (weighting, dedup, k, mutual) in VARIANTS.items():
            t0 = time.time()
            graphs = {}
            for cond, censor in (("honest", True), ("leaky", False)):
                key = (weighting, dedup, censor)
                if key not in cache:
                    cache[key] = build_node_vectors(
                        db, nodes, "condition", censor, weighting=weighting, dedup=dedup
                    )[0]
                graphs[cond] = build_similarity_graph(cache[key], nodes, k=k, mutual=mutual)
            graphs["random"] = build_null_graph(graphs["honest"], seed=0)
            for cond, g in graphs.items():
                save_graph(p.home / "graphs" / task / "variants" / f"{name}_{cond}.npz", g, nodes)
                ccs = max(len(c) for c in __import__("networkx").connected_components(g))
                same = np.mean([u[0] == v[0] for u, v in g.edges]) if g.number_of_edges() else 0.0
                rows.append(
                    {
                        "task": task,
                        "variant": name,
                        "condition": cond,
                        "n_edges": g.number_of_edges(),
                        "mean_degree": 2 * g.number_of_edges() / len(nodes),
                        "largest_cc_fraction": ccs / len(nodes),
                        "same_patient_fraction": float(same),
                        "homophily": class_insensitive_homophily(g, labels)[
                            "class_insensitive_homophily"
                        ],
                    }
                )
            pd.DataFrame(rows).to_csv(out_dir / f"variant_descriptors_{task}.csv", index=False)
            print(f"[{task}] {name:22s} ({time.time() - t0:.0f}s)", flush=True)
    print("wrote variant descriptors")


if __name__ == "__main__":
    main()
