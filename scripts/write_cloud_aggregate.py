"""Summary tables of the cloud run, in the frozen results schema (summary numbers only).

Reads results/cloud/analysis/{contrasts,dose_response,homophily_slope}.csv (local) and writes
results/aggregate/cloud_contrasts.csv, cloud_dose_response.csv and cloud_homophily_slope.csv.

  cloud_contrasts       condition "contrast". graph_variant "<contrast>__<budgets>"; metrics
                        auroc_difference (value = mean over seeds and budgets, ci = 95% two-level
                        bootstrap over seeds and test patients), share_seeds_a_wins, n_seeds.
                        The pre-registered decision follows from the interval and the margin 0.01.
  cloud_dose_response   condition "dose_response". gain of GraphSAGE over the MLP by leak window;
                        ci_low / ci_high are mean -/+ one standard deviation over 3 seeds.
  cloud_strata          condition "stratum". Contrasts within sex and ethnicity groups of the
                        held-out test patients (group sizes, and the difference between two groups).
                        Only groups
                        with at least 20 patients appear; groups with under 30 positive or negative
                        stays carry their sizes but no scores.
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
    st = pd.read_csv(a / "strata.csv")
    st = st[
        st.n_patients.isna() | (st.n_patients >= 20)
    ]  # groups under 20 patients never leave the laptop
    rows = []
    for r in st.itertuples():
        base = f"{r.variable}={r.group}"
        if r.contrast in ("group size", "not analysed"):
            for m, v in (
                ("n_patients", r.n_patients),
                ("n_positive", r.n_positive),
                ("n_negative", r.n_negative),
            ):
                rows.append(
                    {
                        "task": r.task,
                        "condition": "stratum",
                        "graph_variant": f"{base}__size",
                        "metric": m,
                        "value": v,
                    }
                )
        else:
            rows.append(
                {
                    "task": r.task,
                    "condition": "stratum",
                    "graph_variant": f"{base}__{r.contrast}__{r.budgets}",
                    "metric": "auroc_difference",
                    "value": r.mean,
                    "ci_low": r.lo,
                    "ci_high": r.hi,
                }
            )
    write_aggregate(
        pd.DataFrame(rows).drop_duplicates(["task", "graph_variant", "metric"]),
        p.results / "cloud_strata.csv",
    )
    print(
        "wrote cloud_contrasts.csv, cloud_dose_response.csv, cloud_homophily_slope.csv, "
        "cloud_strata.csv"
    )


if __name__ == "__main__":
    main()
