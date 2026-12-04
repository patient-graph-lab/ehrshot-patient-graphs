"""The primary contrast on Stanford's official EHRSHOT few-shot splits (local CPU run).

Labelled stays = the official few-shot training sets (train part of all_shots_data.json), mapped to
our stays by (patient id, prediction time); test stays = every stay of the official test patients
(splits/person_id_map.csv). Hyperparameters are the ones frozen for the cloud run. Descriptive, not
pre-registered: the official test set differs from our own fixed test set.

Local only: per-stay scores go to results/official/ (gitignored). Aggregate table:
results/aggregate/cloud_official_splits.csv (summary numbers, no per-patient rows).

Run: uv run python scripts/phase9_official_splits.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "cloud"))
from runner import Data  # noqa: E402

from ehrgraph.data.derived import load_nodes  # noqa: E402
from ehrgraph.gnn import train  # noqa: E402
from ehrgraph.project import setup  # noqa: E402

TASKS = ["guo_los", "new_hypertension"]
KS = [1, 2, 4, 8, 16, 32, 64, 128]
POOL_KS = [4, 8, 16, 32, 64]  # roughly the 5-50 per class of the cloud run
NETS = ["honest", "honest_tr", "random_tr"]
N_BOOT = 400
MIN_PATIENTS = 20


def main() -> None:
    p = setup()
    data = Data(p.home / "cloud_bundle")
    hp = json.loads(Path("results/cloud/raw/J1/hparams.json").read_text())["hparams"]
    split = pd.read_csv(p.home / "full_release" / "splits" / "person_id_map.csv")
    test_pat = set(split.loc[split.split == "test", "omop_person_id"])
    out = Path("results/official")
    out.mkdir(parents=True, exist_ok=True)
    rows, scores, meta = [], {}, {}
    for task in TASKS:
        nodes = load_nodes(p.embeddings_dir(task))
        y = data.get(task, "y")
        key = {(int(n[0]), pd.Timestamp(n[1])): i for i, n in enumerate(nodes)}
        pid = np.array([int(n[0]) for n in nodes])
        test = np.where(np.isin(pid, list(test_pat)))[0]
        dev = np.setdiff1d(np.arange(len(nodes)), test)
        shots = json.loads(
            (p.home / "full_release" / "benchmark" / task / "all_shots_data.json").read_text()
        )[task]
        x = data.get(task, "clmbr64")
        meta[task] = {"test_stays": len(test), "test_patients": len(np.unique(pid[test]))}
        for k in KS:
            for rep, s in shots[str(k)].items():
                want = [
                    (int(a), pd.Timestamp(t))
                    for a, t in zip(s["patient_ids_train_k"], s["label_times_train_k"], strict=True)
                ]
                sub = np.array(sorted({key[w] for w in want if w in key}), dtype=np.int64)
                assert not set(sub.tolist()) & set(test.tolist()), "official train overlaps test"
                cov = len(sub) / len(want)
                if sub.size < 2 or len(np.unique(y[sub])) < 2:
                    continue
                seed = int(rep)
                cells = [("mlp", "none", data.net(task, "honest", seed)), ("lr", "none", None)]
                cells += [("sage", n, data.net(task, n, seed)) for n in NETS]
                cells += [("gcn", "honest_tr", data.net(task, "honest_tr", seed))]
                for model, net, ei in cells:
                    if ei is None:
                        ei = data.net(task, "honest", seed)
                    sc = train.fit_predict(
                        model, x, y, ei, sub, seed, scale_idx=dev, hp=hp.get(model)
                    )
                    rows.append(
                        dict(
                            task=task,
                            k=k,
                            rep=seed,
                            model=model,
                            net=net,
                            n_labelled=len(sub),
                            coverage=round(cov, 3),
                            auroc=roc_auc_score(y[test], sc[test]),
                        )
                    )
                    scores[f"{task}|{k}|{rep}|{model}|{net}"] = sc[test].astype(np.float16)
            print(task, "k", k, "done", flush=True)
        meta[task]["test_rows"] = test
        meta[task]["y"] = y[test]
        meta[task]["pid"] = pid[test]
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "cells.csv", index=False)
    np.savez_compressed(out / "scores.npz", **{k.replace("|", "__"): v for k, v in scores.items()})
    summarise(cells, scores, meta)


CONTRASTS = {
    "GraphSAGE honest minus MLP": (("sage", "honest"), ("mlp", "none")),
    "GraphSAGE time-respecting minus MLP (primary)": (("sage", "honest_tr"), ("mlp", "none")),
    "GraphSAGE honest minus time-respecting": (("sage", "honest"), ("sage", "honest_tr")),
    "GraphSAGE time-respecting minus random time-respecting": (
        ("sage", "honest_tr"),
        ("sage", "random_tr"),
    ),
    "GCN time-respecting minus MLP": (("gcn", "honest_tr"), ("mlp", "none")),
}


def summarise(cells: pd.DataFrame, scores: dict, meta: dict) -> None:
    rng = np.random.default_rng(0)
    out = []
    for task in TASKS:
        y, pid = meta[task]["y"], meta[task]["pid"]
        upid = np.unique(pid)
        by = {q: np.where(pid == q)[0] for q in upid}
        c = cells[cells.task == task]
        for name, (a, b) in CONTRASTS.items():
            for label, ks in [(f"pooled k={POOL_KS[0]}-{POOL_KS[-1]}", POOL_KS)] + [
                (f"k={k}", [k]) for k in KS
            ]:
                reps = [
                    (k, r)
                    for k in ks
                    for r in sorted(c[c.k == k].rep.unique())
                    if f"{task}|{k}|{r}|{a[0]}|{a[1]}" in scores
                    and f"{task}|{k}|{r}|{b[0]}|{b[1]}" in scores
                ]
                if not reps:
                    continue
                sa = np.stack([scores[f"{task}|{k}|{r}|{a[0]}|{a[1]}"] for k, r in reps]).astype(
                    "float32"
                )
                sb = np.stack([scores[f"{task}|{k}|{r}|{b[0]}|{b[1]}"] for k, r in reps]).astype(
                    "float32"
                )

                def diff(idx, rr, y=y, sa=sa, sb=sb):
                    return np.mean(
                        [
                            roc_auc_score(y[idx], sa[i][idx]) - roc_auc_score(y[idx], sb[i][idx])
                            for i in rr
                        ]
                    )

                allidx = np.arange(len(y))
                est = diff(allidx, range(len(reps)))
                boots = []
                for _ in range(N_BOOT):  # two levels: replicates and test patients
                    pick = rng.choice(upid, len(upid))
                    idx = np.concatenate([by[q] for q in pick])
                    rr = rng.integers(0, len(reps), len(reps))
                    boots.append(diff(idx, rr))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                dec = (
                    "helps"
                    if lo > 0 and est >= 0.01
                    else "no benefit >= 0.01"
                    if lo > -0.01 and hi < 0.01
                    else "inconclusive"
                )
                out.append(
                    dict(
                        task=task,
                        contrast=name,
                        budget=label,
                        n_runs=len(reps),
                        mean_diff=round(est, 4),
                        ci_low=round(lo, 4),
                        ci_high=round(hi, 4),
                        decision=dec,
                        n_test_patients=len(upid),
                    )
                )
    res = pd.DataFrame(out)
    assert (res.n_test_patients >= MIN_PATIENTS).all()
    Path("results/aggregate").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in res.itertuples():  # frozen schema v1.0: one row per measurement
        v = f"{r.contrast}|{r.budget}"
        base = dict(task=r.task, condition="official_split", graph_variant=v, seed=None)
        rows += [
            dict(
                **base,
                metric="auroc_difference",
                value=r.mean_diff,
                ci_low=r.ci_low,
                ci_high=r.ci_high,
            ),
            dict(**base, metric="n_runs", value=float(r.n_runs), ci_low=None, ci_high=None),
            dict(
                **base,
                metric="n_test_patients",
                value=float(r.n_test_patients),
                ci_low=None,
                ci_high=None,
            ),
        ]
    pd.DataFrame(rows).to_csv("results/aggregate/cloud_official_splits.csv", index=False)
    cov = cells.groupby("task").coverage.mean().round(3).to_dict()
    print("coverage of official few-shot stays in our trimmed data:", cov)
    print(meta["guo_los"]["test_stays"], meta["new_hypertension"]["test_stays"])
    print(res[res.budget.str.startswith("pooled")].to_string())


if __name__ == "__main__":
    main()
