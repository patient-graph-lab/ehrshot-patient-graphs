"""Turn the cloud run's per-stay test scores into the contrasts fixed in the analysis plan.

Reads the downloaded packs under results/cloud/raw/ (local only) and writes
results/cloud/analysis/contrasts.csv (local). Each contrast is the mean over seeds and label
budgets of AUROC(a) - AUROC(b) on the held-out test stays, with a two-level bootstrap interval
(seeds and test patients), the share of seeds where `a` won, and the pre-registered decision.

Run: uv run python scripts/analyze_cloud.py [--quick]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ehrgraph.data.derived import load_nodes
from ehrgraph.eval import cloud_analysis as C
from ehrgraph.eval.splits import make_splits
from ehrgraph.project import setup

POOLED = [5, 10, 20, 50]
TASKS = ["guo_los", "new_hypertension"]

#: name -> (cell a, cell b, block). A cell is (model, net, input). Blocks: J2a = 20 seeds.
#: The first contrast of the list is the pre-registered PRIMARY endpoint (long stay).
CONTRASTS = {
    "primary_sage_honest_tr_minus_mlp": (
        ("sage", "honest_tr", "clmbr64"),
        ("mlp", "none", "clmbr64"),
    ),
    "gcn_honest_tr_minus_mlp": (("gcn", "honest_tr", "clmbr64"), ("mlp", "none", "clmbr64")),
    "sage_honest_minus_mlp": (("sage", "honest", "clmbr64"), ("mlp", "none", "clmbr64")),
    "sage_honest_xp_minus_mlp": (("sage", "honest_xp", "clmbr64"), ("mlp", "none", "clmbr64")),
    "self_history_sage_honest_minus_honest_tr": (
        ("sage", "honest", "clmbr64"),
        ("sage", "honest_tr", "clmbr64"),
    ),
    "real_vs_random_tr_sage": (("sage", "honest_tr", "clmbr64"), ("sage", "random_tr", "clmbr64")),
    "real_vs_random_sage": (("sage", "honest", "clmbr64"), ("sage", "random", "clmbr64")),
    "real_vs_random_tr_gcn": (("gcn", "honest_tr", "clmbr64"), ("gcn", "random_tr", "clmbr64")),
}
#: contrasts that need the 5-seed confirmatory block (J2b) next to J2a, on seeds 0 to 4
CONTRASTS_B = {
    "link_route_sage_cheating_minus_honest_tr": (
        ("sage", "cheating", "clmbr64"),
        ("sage", "honest_tr", "clmbr64"),
    ),
    "link_route_gcn_cheating_minus_honest_tr": (
        ("gcn", "cheating", "clmbr64"),
        ("gcn", "honest_tr", "clmbr64"),
    ),
    "own_diagnoses_mlp_leaky_minus_honest": (
        ("mlp", "none", "dx_leaky"),
        ("mlp", "none", "dx_honest"),
    ),
    "dx_sage_leaky_feat_honest_links_minus_honest": (
        ("sage", "honest_tr", "dx_leaky"),
        ("sage", "honest_tr", "dx_honest"),
    ),
    "dx_sage_cheating_links_honest_feat_minus_honest": (
        ("sage", "cheating", "dx_honest"),
        ("sage", "honest_tr", "dx_honest"),
    ),
    "dx_sage_honest_tr_minus_mlp_honest_feat": (
        ("sage", "honest_tr", "dx_honest"),
        ("mlp", "none", "dx_honest"),
    ),
    "dx_sage_cheating_minus_mlp_leaky_feat": (
        ("sage", "cheating", "dx_leaky"),
        ("mlp", "none", "dx_leaky"),
    ),
    "wide_clmbr_sage_honest_minus_mlp": (
        ("sage", "honest", "clmbr"),
        ("mlp", "none", "clmbr"),
    ),
    "wide_clmbr_sage_honest_minus_random": (
        ("sage", "honest", "clmbr"),
        ("sage", "random", "clmbr"),
    ),
}


INVALID_NETS = {"random", "random_tr"}  # J2a/J2b used a rewiring that did nothing (len() of a 2-row
# array); those cells are dropped and replaced by the rerun in J2r.


#: the inductive check (J4, 20 seeds, CLMBR 64 refit on development stays only).
#: The "input" slot of a J4 cell holds the protocol; the no-links MLP is shared by both.
CONTRASTS_J4 = {
    "inductive_sage_minus_mlp": (("sage", "honest_tr", "inductive"), ("mlp", "none", "none")),
    "inductive_gcn_minus_mlp": (("gcn", "honest_tr", "inductive"), ("mlp", "none", "none")),
    "transductive_sage_minus_mlp_same_features": (
        ("sage", "honest_tr", "transductive"),
        ("mlp", "none", "none"),
    ),
    "inductive_minus_transductive_sage": (
        ("sage", "honest_tr", "inductive"),
        ("sage", "honest_tr", "transductive"),
    ),
}


def load_all(raw: Path) -> dict:
    scores = {}
    for name in ("J2a", "J2b", "J2r", "J4"):
        f = raw / name / f"{name}_scores.npz"
        if f.exists():
            for (task, model, k, seed, net, inp), v in C.load_scores(f).items():
                if name != "J2r" and net in INVALID_NETS:
                    continue
                scores[(task, model, net, inp, k, seed)] = v
    return scores


def getter(scores: dict, task: str, cell: tuple):
    """k, seed -> the test scores of one cell."""
    return lambda k, s: scores[(task, cell[0], cell[1], cell[2], k, s)]


def main() -> None:
    quick = "--quick" in sys.argv
    p = setup()
    raw, out = p.root / "results" / "cloud" / "raw", p.root / "results" / "cloud" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    scores = load_all(raw)
    done_path = out / "contrasts.csv"
    rows = pd.read_csv(done_path).to_dict("records") if done_path.exists() else []
    done = {(r["task"], r["contrast"], r["budgets"]) for r in rows}
    if "--force" in sys.argv:
        rows, done = [], set()
    for task in TASKS:
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        nodes = load_nodes(p.embeddings_dir(task))
        y = np.array([int(labels.loc[n]) for n in nodes])
        test = make_splits(nodes, y, seed=0, test_seed=0).test
        yt = y[test]
        groups = np.array([nodes[i][0] for i in test])
        seeds_a = sorted({s for (t, _, _, _, k, s) in scores if t == task and k == 20 and s >= 0})
        for name, (a, b) in {**CONTRASTS, **CONTRASTS_B, **CONTRASTS_J4}.items():
            is_b = name in CONTRASTS_B
            seeds = [s for s in seeds_a if (s < 5 or not is_b)]
            for label, budgets in [
                ("pooled_5_to_50", POOLED),
                ("k5", [5]),
                ("k20", [20]),
                ("all", [0]),
            ]:
                keys_a = [(task, a[0], a[1], a[2], k, s) for k in budgets for s in seeds]
                keys_b = [(task, b[0], b[1], b[2], k, s) for k in budgets for s in seeds]
                if (task, name, label) in done:
                    continue
                if not all(k in scores for k in keys_a + keys_b):
                    continue
                res = C.two_level_diff(
                    getter(scores, task, a),
                    getter(scores, task, b),
                    yt,
                    groups,
                    seeds,
                    budgets,
                    n_boot=150 if quick else (1000 if "primary" in name else 400),
                )
                rows.append(
                    {
                        "task": task,
                        "contrast": name,
                        "budgets": label,
                        "a": "/".join(a),
                        "b": "/".join(b),
                        **{
                            k: res[k]
                            for k in (
                                "mean",
                                "lo",
                                "hi",
                                "n_seeds",
                                "share_seeds_a_wins",
                                "decision",
                            )
                        },
                    }
                )
                pd.DataFrame(rows).to_csv(done_path, index=False)
                print(
                    f"{task:17s} {name:48s} {label:15s} {res['mean']:+.4f} "
                    f"[{res['lo']:+.4f},{res['hi']:+.4f}] {res['decision']}",
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
    print("wrote", out / "contrasts.csv")


if __name__ == "__main__":
    main()
