"""Phase 5 over repeated development splits: combine seeds and summarise.

Each seed re-cuts the development folds (the held-out test patients stay fixed).
Per-seed score = mean over the 5 folds. Reported uncertainty = spread of the
per-seed scores (n seeds), the honest unit because folds within a seed share data.

Run: uv run python scripts/phase5_seeds.py PHASE4_folds.csv SEEDS_DIR OUT_DIR
(PHASE4_folds.csv is seed 0; SEEDS_DIR holds folds_seed{1..}.csv.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from phase5_compare import GNNS, KEY, table  # noqa: E402 (script dir on sys.path)


def load(seed0: str, seeds_dir: str) -> pd.DataFrame:
    d0 = pd.read_csv(seed0).assign(seed=0)
    parts = [d0] + [pd.read_csv(f) for f in sorted(Path(seeds_dir).glob("folds_seed*.csv"))]
    return pd.concat(parts, ignore_index=True)


def per_seed(df: pd.DataFrame, metric: str = "auroc") -> pd.DataFrame:
    return df.groupby([*KEY, "condition", "seed"])[metric].mean().reset_index()


def summarise(vals: pd.Series) -> dict:
    n = len(vals)
    return {
        "mean": vals.mean(),
        "sd": vals.std(ddof=1),
        "min": vals.min(),
        "max": vals.max(),
        "n_pos": int((vals > 0).sum()),
        "n": n,
    }


def main() -> None:
    seed0, seeds_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    df = load(seed0, seeds_dir)
    ps = per_seed(df)
    ps.to_csv(out / "multiseed_per_seed.csv", index=False)
    n_seeds = ps["seed"].nunique()

    wide = ps.pivot_table(index=[*KEY, "seed"], columns="condition", values="auroc").reset_index()
    rows = []
    for name, (a, b) in {
        "leaky_minus_honest": ("leaky", "honest"),
        "honest_minus_random": ("honest", "random"),
    }.items():
        d = wide.assign(delta=wide[a] - wide[b]).dropna(subset=["delta"])
        for k, g in d.groupby(KEY):
            rows.append(
                {"contrast": name, **dict(zip(KEY, k, strict=True)), **summarise(g["delta"])}
            )
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(out / "multiseed_contrasts.csv", index=False)

    hon = ps[ps.condition == "honest"].groupby([*KEY])["auroc"].agg(["mean", "std"]).reset_index()
    hon.to_csv(out / "multiseed_honest_efficacy.csv", index=False)

    # GNN vs CLMBR+LR (honest), paired by seed
    base = ps[(ps.condition == "honest") & (ps.embedding == "clmbr") & (ps.model == "lr")]
    base = base.set_index(["task", "seed"])["auroc"]
    cand = ps[(ps.condition == "honest") & ps.model.isin(GNNS)].copy()
    cand["delta"] = cand.apply(lambda r: r["auroc"] - base[(r["task"], r["seed"])], axis=1)
    top = (
        cand.groupby(KEY)["delta"]
        .apply(lambda s: pd.Series(summarise(s)))
        .unstack()
        .reset_index()
        .sort_values(["task", "mean"], ascending=[True, False])
    )
    top.to_csv(out / "multiseed_gnn_vs_clmbr.csv", index=False)

    lines = [
        f"# Multi-seed development results ({n_seeds} seeds, 5 folds each)\n",
        "AUROC. mean/sd across seeds of the per-seed fold mean. n_pos = seeds with delta > 0.\n",
    ]
    lines += ["\n## Best honest inputs per task (mean AUROC)\n"]
    for t, g in hon.groupby("task"):
        lines += [
            f"\n### {t}\n",
            table(
                g.drop(columns="task")
                .sort_values("mean", ascending=False)
                .head(10)
                .set_index("embedding")
            ),
        ]
    for c in ("leaky_minus_honest", "honest_minus_random"):
        lines += [f"\n## {c}\n"]
        for t, g in contrasts[contrasts.contrast == c].groupby("task"):
            lines += [
                f"\n### {t}\n",
                table(
                    g.drop(columns=["contrast", "task"])
                    .sort_values("mean", ascending=False)
                    .head(12)
                    .set_index("embedding")
                ),
            ]
    lines += ["\n## Best GNN cells minus CLMBR+LR (honest)\n"]
    for t, g in top.groupby("task"):
        lines += [f"\n### {t}\n", table(g.drop(columns="task").head(8).set_index("embedding"))]
    (out / "multiseed_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
