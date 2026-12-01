"""Summary tables of the prediction experiments, in the frozen results schema.

Reads the local per-fold scores (results/phase5/, results/phase6/: never committed)
and writes one row per cell, the mean over seeds, to results/aggregate/:

  prediction_dev.csv       full-label development folds, every input and model
  prediction_fewshot.csv   k labelled stays per class (5, 10, 20, 50) and the
                           full-label reference with the no-links MLP (k = full)

Names follow docs/results-schema.md: condition safe / leaky / null_model, and the
input, model and label budget are appended to the graph_variant. Summary numbers only.

Run: uv run python scripts/write_prediction_aggregate.py [--fewshot]

The few-shot table is written only with --fewshot, once every seed has finished
(the training script saves partial files while it runs).
"""

from __future__ import annotations

import sys

import pandas as pd

from ehrgraph.eval import phase5 as P5
from ehrgraph.eval.aggregate import write_aggregate
from ehrgraph.project import setup


def scores(df: pd.DataFrame, by: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    return P5.per_seed(df, by, "auroc"), P5.per_seed(df, by, "auprc")


def main() -> None:
    p = setup()
    root = p.root / "results"
    cell = ["task", "condition", "embedding", "model"]

    dev = P5.load_dev(root / "phase5")
    rows = P5.aggregate_rows(*scores(dev, cell), "full")
    write_aggregate(rows, p.results / "prediction_dev.csv")

    phase6 = root / "phase6"
    if "--fewshot" in sys.argv and list(phase6.glob("fewshot_seed*.csv")):
        fs = P5.load_fewshot(phase6)
        rows = P5.aggregate_rows(*scores(fs, [*cell, "k"]), "")
        # the full-label rows of the grid models are already in prediction_dev.csv
        keep_full = rows["graph_variant"].str.endswith("_mlp_full")
        rows = rows[keep_full | ~rows["graph_variant"].str.endswith("_full")]
        write_aggregate(rows, p.results / "prediction_fewshot.csv")


if __name__ == "__main__":
    main()
