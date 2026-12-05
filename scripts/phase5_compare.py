"""Phase 5: answer the plan's three questions from Phase 4's per-fold scores.

  1. Embedding efficacy      which representation is the best input, for a linear
                             model and for a GNN? (honest condition only)
  2. Integrity validation    leaky - honest and honest - random, paired on folds
  3. Topology vs trajectory  best GNN vs frozen CLMBR + logistic regression

Reads OUT_folds.csv written by phase4_models.py; writes CSVs and a short
markdown report to the output folder (default results/phase5/, local).

Caveats printed in the report: folds share training data, so the standard
error of a fold difference is optimistic -- read it with the sign count
("k of 5 folds agree"). Choosing the best GNN on the same folds that then
compare it with CLMBR is optimistic for the GNN; the final comparison picks
on the folds and scores once on the held-out test set.

Run: uv run python scripts/phase5_compare.py PHASE4_folds.csv [OUT_DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["task", "embedding", "model"]
GNNS = ["sgc", "gcn", "sage", "gat"]
METRICS = ["auroc", "auprc", "f1"]


def table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """A GitHub markdown table (no extra dependency)."""
    df = df.reset_index()
    cells = [
        [f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in r] for r in df.to_numpy()
    ]
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, rule, *["| " + " | ".join(r) + " |" for r in cells]])


def paired(folds: pd.DataFrame, a: str, b: str, metric: str = "auroc") -> pd.DataFrame:
    """Per (task, embedding, model): mean of (condition a - condition b) over the
    folds, its standard error, and how many folds are positive."""
    wide = folds.pivot_table(index=[*KEY, "fold"], columns="condition", values=metric)
    if a not in wide or b not in wide:
        return pd.DataFrame()
    d = (wide[a] - wide[b]).dropna().rename("delta").reset_index()
    g = d.groupby(KEY)["delta"]
    return pd.DataFrame(
        {
            "delta": g.mean(),
            "se": g.std(ddof=1) / np.sqrt(g.count()),
            "folds_positive": g.apply(lambda s: int((s > 0).sum())),
            "n_folds": g.count(),
        }
    ).reset_index()


def efficacy(folds: pd.DataFrame) -> pd.DataFrame:
    h = folds[folds["condition"] == "honest"]
    m = h.groupby(KEY)[METRICS].mean().reset_index()
    best_gnn = (
        m[m["model"].isin(GNNS)]
        .sort_values("auroc", ascending=False)
        .groupby(["task", "embedding"])
        .head(1)
    )
    lr = m[m["model"] == "lr"].set_index(["task", "embedding"])["auroc"].rename("lr_auroc")
    out = best_gnn.set_index(["task", "embedding"]).join(lr)
    out = out.rename(
        columns={"model": "best_gnn", "auroc": "gnn_auroc", "auprc": "gnn_auprc", "f1": "gnn_f1"}
    )
    out["graph_gain"] = out["gnn_auroc"] - out["lr_auroc"]
    return out.reset_index().sort_values(["task", "gnn_auroc"], ascending=[True, False])


def topology_vs_trajectory(folds: pd.DataFrame) -> pd.DataFrame:
    h = folds[folds["condition"] == "honest"]
    rows = []
    for task, g in h.groupby("task"):
        clm = g[(g["embedding"] == "clmbr") & (g["model"] == "lr")].set_index("fold")
        means = g[g["model"].isin(GNNS)].groupby(["embedding", "model"])["auroc"].mean()
        (emb, model), _ = means.idxmax(), means.max()
        best = g[(g["embedding"] == emb) & (g["model"] == model)].set_index("fold")
        for metric in METRICS:
            d = (best[metric] - clm[metric]).dropna()
            rows.append(
                {
                    "task": task,
                    "best_gnn": f"{model} on {emb}",
                    "metric": metric,
                    "gnn": best[metric].mean(),
                    "clmbr_lr": clm[metric].mean(),
                    "delta": d.mean(),
                    "se": d.std(ddof=1) / np.sqrt(len(d)),
                    "folds_gnn_better": int((d > 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    folds = pd.read_csv(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/phase5")
    out.mkdir(parents=True, exist_ok=True)

    eff = efficacy(folds)
    leak = paired(folds, "leaky", "honest")
    rand = paired(folds, "honest", "random")
    tvt = topology_vs_trajectory(folds)
    for name, df in [("efficacy", eff), ("leaky_minus_honest", leak),
                     ("honest_minus_random", rand), ("topology_vs_trajectory", tvt)]:  # fmt: skip
        df.to_csv(out / f"{name}.csv", index=False)

    lines = ["# Phase 5 report (preliminary: validation folds, test set untouched)\n"]
    lines += ["## 1. Embedding efficacy (honest condition)\n", table(eff), ""]
    if len(leak):
        by_model = leak.groupby(["task", "model"])["delta"].mean().unstack("model")
        by_emb = leak.groupby(["task", "embedding"])["delta"].mean().unstack("task")
        lines += ["## 2a. Leaky - honest, mean AUROC difference by model\n", table(by_model), ""]
        lines += ["Per embedding (mean over models):\n", table(by_emb), ""]
    if len(rand):
        by_model = rand.groupby(["task", "model"])["delta"].mean().unstack("model")
        lines += ["## 2b. Honest - random, mean AUROC difference by model\n", table(by_model), ""]
    lines += ["## 3. Topology vs trajectory (best GNN vs frozen CLMBR + LR)\n", table(tvt), ""]
    (out / "phase5_report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
