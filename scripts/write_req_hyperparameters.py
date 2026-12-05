"""Hyperparameter record for the requirements run: results/aggregate/req_hyperparameters.csv.

One row per (task, model, network, input, tag, setting, measurement); `selected` is 1 for the setting
chosen by the best mean validation AUROC. Summary numbers only (frozen schema v1.0).
Run: uv run python scripts/write_req_hyperparameters.py
"""

from __future__ import annotations

import glob

import pandas as pd

c = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/req/part*.csv"))])
c["tag"] = c["tag"].fillna("")
c = c.drop_duplicates(["task", "model", "net", "input", "cfg", "tag", "seed"])
g = (
    c.groupby(["task", "model", "net", "input", "tag", "cfg"])
    .agg(
        val_auroc=("val_auroc", "mean"),
        kept_epoch=("kept_epoch", "mean"),
        n_seeds=("seed", "count"),
    )
    .reset_index()
)
key = ["task", "model", "net", "input", "tag"]
g["selected"] = g.groupby(key).val_auroc.transform("max") == g.val_auroc
rows = []
for r in g.itertuples():
    dropout, wd = {"A": (0.5, 5e-4), "B": (0.2, 1e-2)}[r.cfg]
    v = f"{r.model}|{r.net}|{r.input}|{r.tag or '-'}|dropout={dropout}|wd={wd}|lr=0.01|hidden=64"
    for m, val in (
        ("val_auroc", r.val_auroc),
        ("kept_epoch_mean", r.kept_epoch),
        ("selected", float(r.selected)),
        ("n_seeds", float(r.n_seeds)),
    ):
        rows.append(
            dict(
                task=r.task,
                condition="req_hyperparameters",
                graph_variant=v,
                metric=m,
                value=round(val, 4),
                ci_low=None,
                ci_high=None,
                seed=None,
            )
        )
pd.DataFrame(rows).to_csv("results/aggregate/req_hyperparameters.csv", index=False)
print(len(rows), "rows")
