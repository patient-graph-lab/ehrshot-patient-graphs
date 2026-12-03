"""Analyses of the development-fold cloud jobs (descriptive, exploratory).

J5 dose-response: how the apparent gain of GraphSAGE over the no-links MLP grows with the amount of
future let into the network (0, 30, 90, 365 days, all of it).
J3 variants: the gain for 11 ways of building the network, against how well each network's links
agree with outcomes (class-insensitive homophily). A slope with a bootstrap interval over the
(variant, network) points; no p-value, because the points are not independent samples.

Reads results/cloud/raw/{J5,J3}/ and results/phase8/variant_descriptors_<task>.csv (local) and
writes results/cloud/analysis/{dose_response,variants_gain,homophily_slope}.csv.

Run: uv run python scripts/analyze_cloud_dev.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ehrgraph.project import setup

KEY = ["task", "k", "seed", "fold"]
WINDOW_NAME = {
    0: "0 days (honest)",
    30: "30 days",
    90: "90 days",
    365: "365 days",
    9999: "all (cheating)",
}


def dose_response(raw) -> pd.DataFrame:
    d = pd.read_csv(raw / "J5" / "J5_dose.csv")
    rows = []
    for inp in ("clmbr64", "dx"):
        mlp = d[(d.model == "mlp") & (d.input == inp)]
        # the links-free reference: CLMBR has one (window -1); the diagnosis summary one per window
        for w in sorted(d[d.window >= 0].window.unique()):
            sage = d[(d.model == "sage") & (d.input == inp) & (d.window == w)]
            ref = mlp[mlp.window == (-1 if inp == "clmbr64" else w)]
            m = sage.merge(ref, on=KEY, suffixes=("_s", "_m"))
            m["gain"] = m.auroc_s - m.auroc_m
            per_seed = m.groupby(["task", "k", "seed"]).gain.mean().reset_index()
            for (task, k), g in per_seed.groupby(["task", "k"]):
                rows.append(
                    {
                        "task": task,
                        "input": inp,
                        "window": WINDOW_NAME[w],
                        "k": k,
                        "gain_mean": g.gain.mean(),
                        "gain_sd_over_seeds": g.gain.std(ddof=1),
                        "n_seeds": len(g),
                        "sage_auroc": m[(m.task == task) & (m.k == k)].auroc_s.mean(),
                        "mlp_auroc": m[(m.task == task) & (m.k == k)].auroc_m.mean(),
                    }
                )
    return pd.DataFrame(rows)


def variants_gain(raw) -> pd.DataFrame:
    d = pd.read_csv(raw / "J3" / "J3_variants.csv")
    mlp = d[d.model == "mlp"][[*KEY, "auroc"]].rename(columns={"auroc": "mlp"})
    sage = d[d.model == "sage"].merge(mlp, on=KEY)
    sage["gain"] = sage.auroc - sage.mlp
    per_seed = sage.groupby(["task", "variant", "cond", "k", "seed"]).gain.mean().reset_index()
    return (
        per_seed.groupby(["task", "variant", "cond", "k"])
        .gain.agg(gain_mean="mean", gain_sd="std", n_seeds="count")
        .reset_index()
    )


def slopes(g: pd.DataFrame, root, n_boot: int = 2000) -> pd.DataFrame:
    """Slope of gain on homophily. Three point sets: every network, the real ones (honest and
    cheating, no random rewiring: random has homophily 0 by construction and always hurts, which
    alone can create a slope), and the honest ones only."""
    rng = np.random.default_rng(0)
    sets = {
        "all networks": ["honest", "leaky", "random"],
        "real networks": ["honest", "leaky"],
        "honest only": ["honest"],
    }
    rows = []
    for task in g.task.unique():
        desc = pd.read_csv(root / "results" / "phase8" / f"variant_descriptors_{task}.csv")
        desc = desc.rename(columns={"condition": "cond"})
        for k, gk in g[g.task == task].groupby("k"):
            for label, conds in sets.items():
                m = gk[gk.cond.isin(conds)].merge(desc, on=["task", "variant", "cond"])
                x, y = m.homophily.to_numpy(), m.gain_mean.to_numpy()
                slope = np.polyfit(x, y, 1)[0]
                boots = []
                for _ in range(n_boot):
                    i = rng.integers(0, len(x), len(x))
                    if np.ptp(x[i]) > 0:
                        boots.append(np.polyfit(x[i], y[i], 1)[0])
                lo, hi = np.percentile(boots, [2.5, 97.5])
                rho = spearmanr(x, y)
                rows.append(
                    {
                        "task": task,
                        "k": k,
                        "points": label,
                        "n_points": len(x),
                        "slope": slope,
                        "ci_low": lo,
                        "ci_high": hi,
                        "spearman": rho.statistic,
                        "x_range": f"{x.min():.3f}-{x.max():.3f}",
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    p = setup()
    raw = p.root / "results" / "cloud" / "raw"
    out = p.root / "results" / "cloud" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    dr = dose_response(raw)
    dr.to_csv(out / "dose_response.csv", index=False)
    vg = variants_gain(raw)
    vg.to_csv(out / "variants_gain.csv", index=False)
    sl = slopes(vg, p.root)
    sl.to_csv(out / "homophily_slope.csv", index=False)
    pd.set_option("display.width", 200)
    print(sl.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
