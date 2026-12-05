"""Figures for the Project 2 report, drawn from the cloud-run summary tables only.

Reads results/cloud/analysis/{contrasts,dose_response}.csv (summary numbers, no per-stay data) and
writes PNGs to results/aggregate/figures/. Run: uv run python scripts/make_report_figures.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehrgraph.project import setup
from ehrgraph.viz import network_figures as nf

TASKS = {"guo_los": "Long stay", "new_hypertension": "New high blood pressure"}
BLUE, RED, GREY = "#1f5fa8", "#c0392b", "#888888"


def forest(ax, rows: pd.DataFrame, labels: list[str]) -> None:
    y = np.arange(len(rows))[::-1]
    ax.errorbar(
        rows["mean"],
        y,
        xerr=[rows["mean"] - rows.lo, rows.hi - rows["mean"]],
        fmt="o",
        color=BLUE,
        ecolor=BLUE,
        capsize=2.5,
        ms=4,
    )
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-0.01, 0.01, color=GREY, alpha=0.18, lw=0)
    ax.set_yticks(y, labels, fontsize=7)


def main() -> None:
    p = setup()
    nf.apply_style()
    a = p.root / "results" / "cloud" / "analysis"
    out = p.root / "results" / "aggregate" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(a / "contrasts.csv")
    pooled = c[c.budgets == "pooled_5_to_50"]

    # 1. standard honest vs time-respecting honest, against the no-links MLP
    keys = [
        ("sage_honest_minus_mlp", "Standard honest network\nminus MLP"),
        ("primary_sage_honest_tr_minus_mlp", "Time-respecting honest\nminus MLP (primary)"),
        ("self_history_sage_honest_minus_honest_tr", "Standard minus\ntime-respecting"),
        ("sage_honest_xp_minus_mlp", "Cross-patient links only\nminus MLP"),
        ("real_vs_random_tr_sage", "Time-respecting honest minus\ntime-respecting random"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, (t, tn) in zip(axes, TASKS.items(), strict=True):
        rows = pd.DataFrame(
            [pooled[(pooled.contrast == k) & (pooled.task == t)].iloc[0] for k, _ in keys]
        )
        forest(ax, rows, [lab for _, lab in keys])
        ax.set_title(tn, fontsize=8)
        ax.set_xlabel("test AUROC difference (shaded: $\\pm$0.01)", fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
    plt.tight_layout()
    plt.savefig(out / "20_standard_vs_time_respecting.png", dpi=200)
    plt.close()

    # 2. the primary contrast by label budget
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    order = [
        ("k5", "5 per class"),
        ("k20", "20 per class"),
        ("pooled_5_to_50", "pooled 5-50"),
        ("all", "all labels"),
    ]
    for ax, (t, tn) in zip(axes, TASKS.items(), strict=True):
        d = c[(c.contrast == "primary_sage_honest_tr_minus_mlp") & (c.task == t)].set_index(
            "budgets"
        )
        x = np.arange(len(order))
        m = np.array([d.loc[b, "mean"] for b, _ in order])
        lo = np.array([d.loc[b, "lo"] for b, _ in order])
        hi = np.array([d.loc[b, "hi"] for b, _ in order])
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="o", color=RED, capsize=3, ms=4)
        ax.axhline(0, color="k", lw=0.8)
        ax.axhspan(-0.01, 0.01, color=GREY, alpha=0.18, lw=0)
        ax.set_xticks(x, [lab for _, lab in order], fontsize=7, rotation=20)
        ax.set_title(tn, fontsize=8)
    axes[0].set_ylabel("GraphSAGE minus MLP\n(test AUROC)", fontsize=7)
    plt.tight_layout()
    plt.savefig(out / "20_primary_by_budget.png", dpi=200)
    plt.close()

    # 3. routes of leakage
    routes = [
        ("own_diagnoses_mlp_leaky_minus_honest", "Own diagnoses\n(MLP)"),
        ("link_route_sage_cheating_minus_honest_tr", "Links alone\n(GraphSAGE, CLMBR)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, (t, tn) in zip(axes, TASKS.items(), strict=True):
        rows = pd.DataFrame(
            [pooled[(pooled.contrast == k) & (pooled.task == t)].iloc[0] for k, _ in routes]
        )
        forest(ax, rows, [lab for _, lab in routes])
        ax.set_title(tn, fontsize=8)
        ax.set_xlabel("leaky minus honest, test AUROC", fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
    plt.tight_layout()
    plt.savefig(out / "20_leak_routes.png", dpi=200)
    plt.close()

    # 4. dose-response (blood pressure, development folds)
    d = pd.read_csv(a / "dose_response.csv")
    hy = d[(d.task == "new_hypertension") & (d.k == 20)]
    own = hy[hy.input == "dx"].set_index("window")["mlp_auroc"]
    lnk = hy[hy.input == "clmbr64"].set_index("window")["gain_mean"]
    lab = [w.replace(" (honest)", "").replace(" (cheating)", "") for w in own.index]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    axes[0].plot(range(len(own)), own.values, "o-", color=BLUE)
    axes[0].set_ylabel("MLP AUROC, own diagnoses", fontsize=7)
    axes[1].plot(range(len(lnk)), lnk.values, "o-", color=RED)
    axes[1].set_ylabel("GraphSAGE gain over MLP\n(links only)", fontsize=7)
    for ax in axes:
        ax.set_xticks(range(len(lab)), lab, fontsize=7, rotation=20)
        ax.set_xlabel("future let into the network", fontsize=7)
    plt.tight_layout()
    plt.savefig(out / "20_dose_response.png", dpi=200)
    plt.close()
    print("wrote 4 figures to", out)


if __name__ == "__main__":
    main()
