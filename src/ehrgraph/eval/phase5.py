"""Phase 5 comparison tables, as library calls the notebooks (18, 19) use.

Everything here works on the per-fold scores the training scripts write
(`results/phase5/`, `results/phase6/`, local, never committed) and returns small
summary tables. Two rules:

  - A score is the mean over the 5 development folds of ONE seed. Uncertainty is
    the spread across seeds, because folds within a seed share training data.
  - Two cells are compared by their DIFFERENCE on the same seed ("paired"), so the
    luck of a particular split cancels out. `n_pos` counts the seeds on which the
    first cell won; a mean difference smaller than its spread is not a finding.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Frozen-schema names for the three graph conditions (docs/results-schema.md).
SCHEMA_CONDITION = {"honest": "safe", "leaky": "leaky", "random": "null_model", "none": "safe"}
BASE_VARIANT = "omop_concept_binary_perpatient_tfidf_mutual_k10"
GRAPHS = ("honest", "leaky", "random")


def load_dev(phase5_dir: Path) -> pd.DataFrame:
    """Full-label development folds: seed 0 plus the repeated seeds."""
    d0 = pd.read_csv(phase5_dir / "phase4_final_folds.csv").assign(seed=0)
    more = [pd.read_csv(f) for f in sorted((phase5_dir / "seeds").glob("folds_seed*.csv"))]
    return pd.concat([d0, *more], ignore_index=True)


def load_fewshot(phase6_dir: Path) -> pd.DataFrame:
    """Few-shot (k labelled stays per class) and full-label (k = 0) runs, if present."""
    files = sorted(phase6_dir.glob("fewshot_seed*.csv")) + sorted(phase6_dir.glob("full_seed*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def expand_graph_free(df: pd.DataFrame) -> pd.DataFrame:
    """Models that read no edge, on features that do not depend on the graph, were run
    once and written with condition "none". Repeat them under each graph so they can be
    paired with the graph models."""
    none = df[df["condition"] == "none"]
    copies = [none.assign(condition=g) for g in GRAPHS]
    return pd.concat([df[df["condition"] != "none"], *copies], ignore_index=True)


def per_seed(df: pd.DataFrame, by: list[str], metric: str = "auroc") -> pd.DataFrame:
    """Mean over folds, one row per seed and cell."""
    return df.groupby([*by, "seed"])[metric].mean().rename("value").reset_index()


def summarise(delta: pd.Series) -> dict:
    return {
        "mean": delta.mean(),
        "sd": delta.std(ddof=1) if len(delta) > 1 else np.nan,
        "n_pos": int((delta > 0).sum()),
        "n": len(delta),
    }


def paired_contrast(ps: pd.DataFrame, factor: str, a: str, b: str, by: list[str]) -> pd.DataFrame:
    """`a` minus `b` on the same seed, for every cell in `by` (the factor is the column
    that tells the two apart: "condition", "model", ...)."""
    wide = ps.pivot_table(index=[*by, "seed"], columns=factor, values="value").reset_index()
    if a not in wide or b not in wide:
        return pd.DataFrame(columns=[*by, "mean", "sd", "n_pos", "n"])
    wide["delta"] = wide[a] - wide[b]
    rows = [
        {**dict(zip(by, k if isinstance(k, tuple) else (k,), strict=True)), **summarise(g["delta"])}
        for k, g in wide.dropna(subset=["delta"]).groupby(by)
    ]
    return pd.DataFrame(rows)


def leaderboard(ps: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and spread of the per-seed scores, best first."""
    g = ps.groupby(by)["value"].agg(mean="mean", sd="std", n="count").reset_index()
    return g.sort_values("mean", ascending=False).reset_index(drop=True)


def aggregate_rows(
    ps_auroc: pd.DataFrame, ps_auprc: pd.DataFrame, suffix: str | pd.Series
) -> pd.DataFrame:
    """Frozen-schema rows (task, condition, graph_variant, metric, value, ...) from
    per-seed scores: one row per cell, the mean over seeds, with the lowest and highest
    seed as `ci_low` / `ci_high` (a range over seeds, not a percentile interval).
    `suffix` names the label budget ("full") when there is no `k` column; with one,
    k = 0 is "full" and the rest "k5", "k10", ... Summary numbers only; nothing per patient."""
    out = []
    for metric, ps in (("auroc", ps_auroc), ("auprc", ps_auprc)):
        g = ps.groupby(["task", "condition", "embedding", "model", *(["k"] if "k" in ps else [])])
        m = g["value"].agg(value="mean", lo="min", hi="max").reset_index()
        label = m["k"].map(lambda k: "full" if k == 0 else f"k{k}") if "k" in m else suffix
        out.append(
            pd.DataFrame(
                {
                    "task": m["task"],
                    "condition": m["condition"].map(SCHEMA_CONDITION),
                    "graph_variant": BASE_VARIANT
                    + "_"
                    + m["embedding"]
                    + "_"
                    + m["model"]
                    + "_"
                    + label,
                    "metric": metric,
                    "value": m["value"],
                    "ci_low": m["lo"],
                    "ci_high": m["hi"],
                    "seed": np.nan,
                }
            )
        )
    return pd.concat(out, ignore_index=True)
