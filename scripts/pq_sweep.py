"""Re-check node2vec p and q on this branch's networks, without outcome labels.

Uses Ean's label-free criterion (ehrgraph.gnn.n2v_sweep): hide 10% of the links,
train node2vec on the rest, score hidden links vs random non-links between
DIFFERENT patients (`auc_diff`). Both questions x honest and cheating networks,
so the choice is not tuned to one network. Selection: one-standard-error rule,
preferring p = q = 1 if it is within one SE of the best.

Outcome AUROC of the chosen setting is printed afterwards as a CHECK only.
Run: uv run python scripts/pq_sweep.py OUT.csv
"""

import sys

import numpy as np

from ehrgraph.eval.splits import make_splits
from ehrgraph.gnn.n2v_sweep import label_of, pick_one_se, run_sweep, summarize
from ehrgraph.gnn.node_features import node2vec_block
from ehrgraph.netstats.task_analysis import task_graphs_from_labels
from ehrgraph.project import setup

BASE = {
    "window": 1, "dim": 64, "epochs": 5, "negatives": 5, "neg_power": 1.0,
    "weighted": False, "num_walks": 10, "walk_length": 30,
}  # fmt: skip
GRID = [0.25, 0.5, 1.0, 2.0, 4.0]


def main() -> None:
    out = sys.argv[1]
    p = setup()
    db = p.diagnoses
    targets, tgs = {}, {}
    for task in ("guo_los", "new_hypertension"):
        df = p.labels(task)
        df = df[df["patient_id"].isin(set(db))].reset_index(drop=True)
        tg = task_graphs_from_labels(db, df, task, clmbr_path=None, n_null=1, k=10)
        tgs[task] = tg
        for cond in ("safe", "leaky"):
            targets[f"{task}/{cond}"] = (tg.graphs[cond], tg.nodes)
    configs = [{"p": a, "q": b} for a in GRID for b in GRID]
    df = run_sweep(configs, targets, BASE, seeds=(0, 1))
    df.to_csv(out, index=False)
    sm = summarize(df)
    default = label_of({"p": 1.0, "q": 1.0})
    pick = pick_one_se(sm, prefer=default)
    print("\ntop 8 by link-prediction AUROC (different-patient links):")
    print(sm[["score", "se", "within_1se"]].round(4).sort_values("score", ascending=False).head(8))
    print("\ndefault p=q=1:", sm.loc[default, ["score", "se"]].round(4).to_dict())
    print("one-SE pick:", pick, sm.loc[pick, ["score", "se"]].round(4).to_dict())

    # check only: outcome AUROC of default vs picked, on the validation folds
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    chosen = {k: float(sm.loc[pick, k]) for k in ("p", "q")}
    for task, tg in tgs.items():
        y = np.array([tg.labels[n] for n in tg.nodes])
        sp = make_splits(tg.nodes, y, seed=0)
        for cond in ("safe", "leaky"):
            for tag, pq in (("default", {"p": 1.0, "q": 1.0}), ("picked", chosen)):
                z = node2vec_block(tg.graphs[cond], tg.nodes, seed=0, **{**BASE, **pq}).values
                s = []
                for tr, va in sp.folds:
                    sc = StandardScaler().fit(z[tr])
                    m = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(z[tr]), y[tr])
                    s.append(roc_auc_score(y[va], m.predict_proba(sc.transform(z[va]))[:, 1]))
                print(f"check {task:17s} {cond:5s} {tag:8s} outcome AUROC {np.mean(s):.3f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
