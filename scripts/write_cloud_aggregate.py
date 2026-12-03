"""Summary tables of the cloud run, in the frozen results schema (summary numbers only).

Reads results/cloud/analysis/{contrasts,dose_response,homophily_slope}.csv (local) and writes
results/aggregate/cloud_contrasts.csv, cloud_dose_response.csv and cloud_homophily_slope.csv.

  cloud_contrasts       condition "contrast". graph_variant "<contrast>__<budgets>"; metrics
                        auroc_difference (value = mean over seeds and budgets, ci = 95% two-level
                        bootstrap over seeds and test patients), share_seeds_a_wins, n_seeds.
                        The pre-registered decision follows from the interval and the margin 0.01.
  cloud_dose_response   condition "dose_response". gain of GraphSAGE over the MLP by leak window;
                        ci_low / ci_high are mean -/+ one standard deviation over 3 seeds.
  cloud_homophily_slope condition "homophily_slope". slope of gain on homophily, bootstrap interval
                        over the (variant, network) points.

Run: uv run python scripts/write_cloud_aggregate.py
"""

from __future__ import annotations

import pandas as pd

from ehrgraph.eval.aggregate import write_aggregate
from ehrgraph.project import setup


def main() -> None:
    p = setup()
    a = p.root / "results" / "cloud" / "analysis"

    c = pd.read_csv(a / "contrasts.csv")
    rows = []
    for r in c.itertuples():
        v = f"{r.contrast}__{r.budgets}"
        rows += [
            {
                "task": r.task,
                "condition": "contrast",
                "graph_variant": v,
                "metric": "auroc_difference",
                "value": r.mean,
                "ci_low": r.lo,
                "ci_high": r.hi,
            },
            {
                "task": r.task,
                "condition": "contrast",
                "graph_variant": v,
                "metric": "share_seeds_a_wins",
                "value": r.share_seeds_a_wins,
            },
            {
                "task": r.task,
                "condition": "contrast",
                "graph_variant": v,
                "metric": "n_seeds",
                "value": r.n_seeds,
            },
        ]
    write_aggregate(pd.DataFrame(rows), p.results / "cloud_contrasts.csv")

    d = pd.read_csv(a / "dose_response.csv")
    rows = []
    for r in d.itertuples():
        v = f"{r.input}__{r.window.split(' ')[0]}__k{r.k}"
        rows.append(
            {
                "task": r.task,
                "condition": "dose_response",
                "graph_variant": v,
                "metric": "auroc_gain_over_mlp",
                "value": r.gain_mean,
                "ci_low": r.gain_mean - r.gain_sd_over_seeds,
                "ci_high": r.gain_mean + r.gain_sd_over_seeds,
            }
        )
    write_aggregate(pd.DataFrame(rows), p.results / "cloud_dose_response.csv")

    s = pd.read_csv(a / "homophily_slope.csv")
    rows = [
        {
            "task": r.task,
            "condition": "homophily_slope",
            "graph_variant": f"{r.points.replace(' ', '_')}__k{r.k}",
            "metric": "slope_of_gain_on_homophily",
            "value": r.slope,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
        }
        for r in s.itertuples()
    ]
    write_aggregate(pd.DataFrame(rows), p.results / "cloud_homophily_slope.csv")
    print("wrote cloud_contrasts.csv, cloud_dose_response.csv, cloud_homophily_slope.csv")


if __name__ == "__main__":
    main()
