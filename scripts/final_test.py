"""Final evaluation: select on the development folds, score the test set once.

1. Selection (development folds only, all seeds): per task, the GNN setup
   (embedding x model among SGC / GCN / GraphSAGE / GAT, honest condition) with
   the best mean AUROC over seeds x folds. CLMBR + logistic regression is the
   fixed baseline.
2. Test: for each seed, train on every non-test stay (labels of test stays are
   never used) and score the test stays. The held-out test patients are the same
   for every seed (test_seed = 0).
3. Uncertainty: scores are averaged over seeds per stay, then test PATIENTS are
   resampled (2000 bootstrap draws; all of a patient's stays move together).
   Differences are paired on the same draws.

Test cells: the baseline; the selected GNN in the honest, leaky and random
conditions; and a leakage probe (diagnosis SVD + GCN in all three conditions),
because CLMBR features do not change with the condition.

Secondary, pre-declared check (temporal): with a random patient split, a test stay
can be linked to a training stay from years later, so the "honest" graph is
honest per stay but not in calendar time. Here training labels come only from
non-test stays indexed BEFORE a cutoff (the 70th percentile of development index
dates, fixed from development data), and the scored stays are test stays indexed
AT OR AFTER it. Cells: baseline, selected GNN honest, selected GNN random.

`--dry` scores validation fold 0 instead of the test set, to check the code
without touching the test patients.

Run: uv run python -u scripts/final_test.py OUT_DIR SEEDS_FOLDS.csv [...] [--dry]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ehrgraph.eval.splits import make_splits
from ehrgraph.gnn.experiment import load_bundle, reseed_walk_blocks
from ehrgraph.gnn.train import fit_predict, metrics
from ehrgraph.project import setup

TASKS = ["guo_los", "new_hypertension"]
GNNS = ["sgc", "gcn", "sage", "gat"]
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 2000


def select(dev: pd.DataFrame) -> dict:
    """Best honest GNN (embedding, model) per task by mean dev AUROC."""
    h = dev[(dev["condition"] == "honest") & dev["model"].isin(GNNS)]
    m = h.groupby(["task", "embedding", "model"])["auroc"].mean()
    return {t: m.loc[t].idxmax() for t in m.index.get_level_values(0).unique()}


def bootstrap(y, scores: dict, patients, n=N_BOOT, seed=0) -> pd.DataFrame:
    """AUROC / AUPRC with 95% intervals (patient bootstrap) for each named score
    vector, plus every difference against the baseline on the same draws."""
    rng = np.random.default_rng(seed)
    by_patient = pd.Series(np.arange(len(y))).groupby(patients).apply(np.array)
    ids = by_patient.index.to_numpy()
    draws = {k: {"auroc": [], "auprc": []} for k in scores}
    for _ in range(n):
        pick = np.concatenate(by_patient.loc[rng.choice(ids, len(ids))].to_numpy())
        if y[pick].min() == y[pick].max():
            continue
        for k, s in scores.items():
            draws[k]["auroc"].append(roc_auc_score(y[pick], s[pick]))
            draws[k]["auprc"].append(average_precision_score(y[pick], s[pick]))
    rows = []
    for k, s in scores.items():
        for m, fn in (("auroc", roc_auc_score), ("auprc", average_precision_score)):
            d = np.array(draws[k][m])
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"cell": k, "metric": m, "point": fn(y, s), "ci_low": lo, "ci_high": hi})
    base = next(iter(scores))
    for k in list(scores)[1:]:
        for m in ("auroc", "auprc"):
            d = np.array(draws[k][m]) - np.array(draws[base][m])
            fn = roc_auc_score if m == "auroc" else average_precision_score
            lo, hi = np.percentile(d, [2.5, 97.5])
            point = fn(y, scores[k]) - fn(y, scores[base])
            rows.append(
                {
                    "cell": f"{k} minus {base}",
                    "metric": m,
                    "point": point,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--dry"]
    dry = "--dry" in sys.argv
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    dev = pd.concat([pd.read_csv(f) for f in args[1:]], ignore_index=True)
    seeds = SEEDS[:1] if dry else SEEDS
    chosen = select(dev)
    print("selected on development folds:", chosen, flush=True)
    p = setup()
    all_rows, report, temporal = [], [], []
    for task in TASKS:
        emb, model = chosen[task]
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        b = load_bundle(p, task, labels)
        y = b["y"]
        pid = np.array([n[0] for n in b["nodes"]])
        sp0 = make_splits(b["nodes"], y, seed=0, test_seed=0)
        eval_idx = sp0.folds[0][1] if dry else sp0.test
        train_idx = sp0.folds[0][0] if dry else sp0.dev
        cells = {
            "clmbr+lr (baseline)": ("honest", "clmbr", "lr"),
            f"{emb}+{model} honest": ("honest", emb, model),
            f"{emb}+{model} leaky": ("leaky", emb, model),
            f"{emb}+{model} random": ("random", emb, model),
            "dx_svd+gcn honest": ("honest", "dx_svd", "gcn"),
            "dx_svd+gcn leaky": ("leaky", "dx_svd", "gcn"),
            "dx_svd+gcn random": ("random", "dx_svd", "gcn"),
        }
        per_seed = {k: [] for k in cells}
        for s in seeds:
            blocks = reseed_walk_blocks(b, s)
            for k, (cond, e, m) in cells.items():
                sc = fit_predict(m, blocks[cond][e].values, y, b["edges"][cond], train_idx, s)
                per_seed[k].append(sc[eval_idx])
                prev = float(y[train_idx].mean())
                m_ = metrics(y[eval_idx], sc[eval_idx], prev)
                all_rows.append({"task": task, "cell": k, "seed": s, **m_})
            print(f"[{task}] seed {s} done", flush=True)
        avg = {k: np.mean(v, axis=0) for k, v in per_seed.items()}
        bt = bootstrap(y[eval_idx], avg, pid[eval_idx])
        bt.insert(0, "task", task)
        report.append(bt)

        # temporal robustness (see module docstring)
        year = np.array([pd.Timestamp(n[1]).year for n in b["nodes"]])
        cutoff = int(np.percentile(year[train_idx], 70))
        t_train = train_idx[year[train_idx] < cutoff]
        t_eval = eval_idx[year[eval_idx] >= cutoff]
        tcells = {k: cells[k] for k in ("clmbr+lr (baseline)", f"{emb}+{model} honest")}
        tcells[f"{emb}+{model} random"] = cells[f"{emb}+{model} random"]
        tscores = {k: [] for k in tcells}
        for s in seeds:
            blocks = reseed_walk_blocks(b, s)
            for k, (cond, e, m) in tcells.items():
                sc = fit_predict(m, blocks[cond][e].values, y, b["edges"][cond], t_train, s)
                tscores[k].append(sc[t_eval])
        tb = bootstrap(y[t_eval], {k: np.mean(v, axis=0) for k, v in tscores.items()}, pid[t_eval])
        tb.insert(0, "task", task)
        tb.insert(1, "setting", f"temporal: train<{cutoff}, score>={cutoff}")
        temporal.append(tb)
        print(
            f"[{task}] temporal cutoff {cutoff}: train {len(t_train)}, score {len(t_eval)}",
            flush=True,
        )
    pd.DataFrame(all_rows).to_csv(out / "per_seed.csv", index=False)
    res = pd.concat(report, ignore_index=True)
    tres = pd.concat(temporal, ignore_index=True)
    res.to_csv(out / ("dry_run.csv" if dry else "test_results.csv"), index=False)
    tres.to_csv(out / ("dry_run_temporal.csv" if dry else "test_results_temporal.csv"), index=False)
    print(res.round(3).to_string(index=False))
    print(tres.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
