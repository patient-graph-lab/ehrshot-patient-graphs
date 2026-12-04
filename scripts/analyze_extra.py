"""Summaries of the phase-11 runs -> results/aggregate/req_extra.csv (frozen schema, summary rows).

Per (task, tag, model, network, input) the setting with the best mean validation AUROC is used; the
value is the mean test AUROC over 5 seeds with the sd in `auroc_sd`; scale rows also carry the seed-
paired difference to the no-links MLP on the same patient subset (mean, sd).
Run: uv run python scripts/analyze_extra.py
"""

from __future__ import annotations

import glob

import pandas as pd

c = pd.concat(
    [pd.read_csv(f) for f in sorted(glob.glob("results/extra/part*.csv"))], ignore_index=True
)
c["tag"] = c["tag"].fillna("")
c = c.drop_duplicates(["task", "tag", "model", "net", "input", "cfg", "seed"])
k = ["task", "tag", "model", "net", "input"]
best = c.groupby(k + ["cfg"]).val_auroc.mean().reset_index()
best = best.loc[best.groupby(k).val_auroc.idxmax(), k + ["cfg"]]
c = c.merge(best, on=k + ["cfg"])
rows = []


def add(task, cond, var, metric, val, sd=None):
    rows.append(
        dict(
            task=task,
            condition=cond,
            graph_variant=var,
            metric=metric,
            value=round(float(val), 4),
            ci_low=None,
            ci_high=None,
            seed=sd,
        )
    )


for (task, tag, model, net, inp), g in c.groupby(k):
    cond = {"unweighted": "req_weight", "cosine": "req_weight", "bipartite": "req_bipartite"}.get(
        tag
    )
    if tag.startswith("frac"):
        cond = "req_scale"
    if cond is None:
        cond = "req_features"
    var = f"{model}|{net}|{inp}|{tag or '-'}"
    add(task, cond, var, "auroc", g.auroc.mean())
    add(task, cond, var, "auroc_sd", g.auroc.std(ddof=1))
    add(task, cond, var, "auprc", g.auprc.mean())
    add(task, cond, var, "n_seeds", len(g))
    if tag.startswith("frac") and model != "mlp":
        base = c[(c.task == task) & (c.tag == tag) & (c.model == "mlp")].set_index("seed").auroc
        diff = g.set_index("seed").auroc - base
        add(task, cond, var + "|minus_mlp", "auroc_difference", diff.mean())
        add(task, cond, var + "|minus_mlp", "auroc_difference_sd", diff.std(ddof=1))
pd.DataFrame(rows).to_csv("results/aggregate/req_extra.csv", index=False)
print(len(rows), "rows")
