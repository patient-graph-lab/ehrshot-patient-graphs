"""Tables and figures for the Project 2 requirements (phase10 results; local scores -> summaries).

Per (task, model, network, input) the setting (dropout / weight decay) with the best mean VALIDATION
AUROC over the five seeds is used. Reported: test AUROC and AUPRC as mean +/- sd over 5 seeds, and a
95% interval from a two-level bootstrap (seeds, then test patients). Differences are paired by seed.
Writes results/aggregate/req_*.csv (summary rows only) and figures/21_*.png. Subgroups need 20+ test
patients and 30+ of each class, as before.

Run: uv run python scripts/analyze_requirements.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ehrgraph.data.derived import load_nodes
from ehrgraph.project import setup

REQ = Path("results/req")
AGG = Path("results/aggregate")
FIG = AGG / "figures"
TASKS = ["guo_los", "new_hypertension"]
TASK_NAME = {"guo_los": "Long stay", "new_hypertension": "High blood pressure"}
N_BOOT = 400
SPLIT = "||"


def load():
    cells = pd.concat([pd.read_csv(f) for f in sorted(REQ.glob("part*.csv"))], ignore_index=True)
    cells["tag"] = cells["tag"].fillna("")
    cells = cells.drop_duplicates(["task", "model", "net", "input", "cfg", "tag", "seed"])
    scores = {}
    for f in REQ.glob("part*_scores_*.npz"):
        z = np.load(f)
        scores |= {k: z[k].astype("float32") for k in z.files}
    hist = {}
    for f in REQ.glob("part*_hist_*.json"):
        hist |= json.loads(f.read_text())
    return cells, scores, hist


def key(r, seed=None):
    s = r.seed if seed is None else seed
    return "__".join([r.task, r.model, r.net, r.input, r.cfg, r.tag or "-", str(s)])


def best_cfg(cells: pd.DataFrame) -> pd.DataFrame:
    g = (
        cells.groupby(["task", "model", "net", "input", "tag", "cfg"])
        .val_auroc.mean()
        .reset_index()
    )
    idx = g.groupby(["task", "model", "net", "input", "tag"]).val_auroc.idxmax()
    keep = g.loc[idx, ["task", "model", "net", "input", "tag", "cfg"]]
    return cells.merge(keep, on=["task", "model", "net", "input", "tag", "cfg"])


def setup_test(p, task):
    nodes = load_nodes(p.embeddings_dir(task))
    import sys

    sys.path.insert(0, "scripts/cloud")
    from runner import Data

    d = Data(p.home / "cloud_bundle")
    y, test = d.get(task, "y"), d.get(task, "test")
    pid = np.array([int(nodes[i][0]) for i in test])
    person = pd.read_csv(
        p.home / "omop" / "person.csv", usecols=["person_id", "gender_concept_id", "year_of_birth"]
    ).set_index("person_id")
    yr = np.array([pd.Timestamp(nodes[i][1]).year for i in test])
    age = yr - person.loc[pid, "year_of_birth"].to_numpy()
    sex = np.where(person.loc[pid, "gender_concept_id"].to_numpy() == 8532, "female", "male")
    return y[test], pid, age, sex


def boot_ci(fn, ids_by_patient, upid, rng, n=N_BOOT):
    vals = []
    for _ in range(n):
        pick = rng.choice(upid, len(upid))
        idx = np.concatenate([ids_by_patient[q] for q in pick])
        vals.append(fn(idx))
    return np.percentile(vals, [2.5, 97.5])


def main():
    p = setup()
    cells, scores, hist = load()
    cells = best_cfg(cells)
    rng = np.random.default_rng(0)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    out_csv = AGG / "req_results.csv"

    def add(task, cond, var, metric, v, lo=None, hi=None, sd=None):
        rows.append(
            dict(
                task=task,
                condition=cond,
                graph_variant=var,
                metric=metric,
                value=v,
                ci_low=lo,
                ci_high=hi,
                seed=sd,
            )
        )

    T = {t: setup_test(p, t) for t in TASKS}
    for task in TASKS:
        y, pid, age, sex = T[task]
        upid = np.unique(pid)
        by = {q: np.where(pid == q)[0] for q in upid}
        c = cells[cells.task == task]
        for (model, net, inp, tag), g in c.groupby(["model", "net", "input", "tag"]):
            seeds = sorted(g.seed.unique())
            ss = np.stack([scores[key(r)] for r in g.itertuples()])
            var = f"{model}|{net}|{inp}|{tag or '-'}"
            a = g.auroc.to_numpy()
            ap = g.auprc.to_numpy()

            def mean_auc(idx, ss=ss, y=y):
                return np.mean([roc_auc_score(y[idx], s[idx]) for s in ss])

            lo, hi = boot_ci(mean_auc, by, upid, rng, 150)
            cond = (
                "req_main"
                if not tag and inp == "clmbr64"
                else ("req_ablation" if tag else "req_features")
            )
            add(task, cond, var, "auroc", a.mean(), lo, hi)
            add(task, cond, var, "auroc_sd", a.std(ddof=1))
            add(task, cond, var, "auprc", ap.mean())
            add(task, cond, var, "auprc_sd", ap.std(ddof=1))
            add(task, cond, var, "n_seeds", float(len(seeds)))
            add(task, cond, var, "kept_epoch_mean", float(g.kept_epoch.mean()))
            add(task, cond, var, "val_auroc", float(g.val_auroc.mean()))
        add(task, "req_class_balance", "test", "positive_rate", float(y.mean()))
        add(task, "req_class_balance", "test", "n_stays", float(len(y)))
        add(task, "req_class_balance", "test", "n_patients", float(len(upid)))

    def paired(task, a, b, name, metric="auroc", fn=roc_auc_score):
        y, pid, *_ = T[task]
        c = cells[cells.task == task]
        pa = c[(c.model == a[0]) & (c.net == a[1]) & (c.input == a[2]) & (c.tag == a[3])]
        pb = c[(c.model == b[0]) & (c.net == b[1]) & (c.input == b[2]) & (c.tag == b[3])]
        common = sorted(set(pa.seed) & set(pb.seed))
        if not common:
            return
        sa = np.stack([scores[key(pa[pa.seed == s].iloc[0])] for s in common])
        sb = np.stack([scores[key(pb[pb.seed == s].iloc[0])] for s in common])
        upid = np.unique(pid)
        by = {q: np.where(pid == q)[0] for q in upid}

        def d(idx):
            return np.mean(
                [fn(y[idx], u[idx]) - fn(y[idx], v[idx]) for u, v in zip(sa, sb, strict=True)]
            )

        est = d(np.arange(len(y)))
        lo, hi = boot_ci(d, by, upid, rng, 200)
        add(task, "req_paired", name, f"{metric}_difference", est, lo, hi)

    P = [
        (
            "GraphSAGE minus MLP (honest)",
            ("sage", "honest", "clmbr64", ""),
            ("mlp", "none", "clmbr64", ""),
        ),
        (
            "GCN minus MLP (honest)",
            ("gcn", "honest", "clmbr64", ""),
            ("mlp", "none", "clmbr64", ""),
        ),
        (
            "GAT minus MLP (honest)",
            ("gat", "honest", "clmbr64", ""),
            ("mlp", "none", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus MLP",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("mlp", "none", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus GraphSAGE (honest)",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("sage", "honest", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus GraphSAGE (time-respecting)",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("sage", "honest_tr", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus GAT (honest)",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("gat", "honest", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus GCN (honest)",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("gcn", "honest", "clmbr64", ""),
        ),
        (
            "TR-SAGE real minus random links",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("trsage", "random_tr", "clmbr64", ""),
        ),
        (
            "GraphSAGE real minus random links",
            ("sage", "honest", "clmbr64", ""),
            ("sage", "random", "clmbr64", ""),
        ),
        (
            "GCN real minus random links",
            ("gcn", "honest", "clmbr64", ""),
            ("gcn", "random", "clmbr64", ""),
        ),
        (
            "GAT real minus random links",
            ("gat", "honest", "clmbr64", ""),
            ("gat", "random", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus no-gate variant",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("trsage_nogate", "honest_tr", "clmbr64", "nogate"),
        ),
        (
            "TR-SAGE minus no-decay variant",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("trsage_nodecay", "honest_tr", "clmbr64", "nodecay"),
        ),
    ]
    P += [
        (
            "GCN minus MLP (time-respecting)",
            ("gcn", "honest_tr", "clmbr64", ""),
            ("mlp", "none", "clmbr64", ""),
        ),
        (
            "GraphSAGE minus MLP (time-respecting)",
            ("sage", "honest_tr", "clmbr64", ""),
            ("mlp", "none", "clmbr64", ""),
        ),
        (
            "GAT minus MLP (time-respecting)",
            ("gat", "honest_tr", "clmbr64", ""),
            ("mlp", "none", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus GCN (time-respecting)",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("gcn", "honest_tr", "clmbr64", ""),
        ),
        (
            "TR-SAGE minus GAT (time-respecting)",
            ("trsage", "honest_tr", "clmbr64", ""),
            ("gat", "honest_tr", "clmbr64", ""),
        ),
    ]
    for task in TASKS:
        for name, a, b in P:
            paired(task, a, b, name)
        for name, a, b in P[:5]:
            paired(task, a, b, name, "auprc", average_precision_score)

    # ---- subgroups (sex, age bands) for the main models
    main = [
        ("lr", "none"),
        ("mlp", "none"),
        ("gcn", "honest"),
        ("sage", "honest"),
        ("gat", "honest"),
        ("trsage", "honest_tr"),
    ]
    for task in TASKS:
        y, pid, age, sex = T[task]
        bands = {"age<45": age < 45, "age45-64": (age >= 45) & (age < 65), "age65+": age >= 65}
        groups = {f"sex={v}": sex == v for v in ("female", "male")} | {
            f"{k}": m for k, m in bands.items()
        }
        c = cells[(cells.task == task) & (cells.input == "clmbr64") & (cells.tag == "")]
        for gname, mask in groups.items():
            npat = len(np.unique(pid[mask]))
            npos, nneg = int(y[mask].sum()), int((1 - y[mask]).sum())
            if npat < 20:
                continue  # omitted entirely
            add(task, "req_subgroup_size", gname, "n_patients", float(npat))
            add(task, "req_subgroup_size", gname, "n_positive", float(npos))
            if min(npos, nneg) < 30:
                continue
            idx = np.where(mask)[0]
            for model, net in main:
                g = c[(c.model == model) & (c.net == net)]
                v = [roc_auc_score(y[idx], scores[key(r)][idx]) for r in g.itertuples()]
                add(
                    task,
                    "req_subgroup",
                    f"{model}|{net}|{gname}",
                    "auroc",
                    float(np.mean(v)),
                    None,
                    None,
                )
                add(
                    task,
                    "req_subgroup",
                    f"{model}|{net}|{gname}",
                    "auroc_sd",
                    float(np.std(v, ddof=1)),
                )
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    # ---- figures: ROC / PR, confusion, training curves, comparison bars
    colors = {
        "lr": "#7a7a7a",
        "mlp": "#222222",
        "gcn": "#2a9d8f",
        "sage": "#1f77b4",
        "gat": "#9467bd",
        "trsage": "#d62728",
    }
    label = {
        "lr": "Logistic reg.",
        "mlp": "MLP (no links)",
        "gcn": "GCN",
        "sage": "GraphSAGE",
        "gat": "GAT",
        "trsage": "TR-SAGE (ours)",
    }
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.6))
    for j, task in enumerate(TASKS):
        y = T[task][0]
        c = cells[(cells.task == task) & (cells.input == "clmbr64") & (cells.tag == "")]
        for model, net in main:
            g = c[(c.model == model) & (c.net == net)]
            if g.empty:
                continue
            s = np.mean([scores[key(r)] for r in g.itertuples()], axis=0)
            fpr, tpr, _ = roc_curve(y, s)
            ax[0, j].plot(
                fpr,
                tpr,
                color=colors[model],
                label=f"{label[model]} ({roc_auc_score(y, s):.3f})",
                lw=1.6,
            )
            pr, rc, _ = precision_recall_curve(y, s)
            ax[1, j].plot(
                rc,
                pr,
                color=colors[model],
                label=f"{label[model]} ({average_precision_score(y, s):.3f})",
                lw=1.6,
            )
        ax[0, j].plot([0, 1], [0, 1], ":", color="grey")
        ax[1, j].axhline(y.mean(), ls=":", color="grey")
        ax[0, j].set(
            title=f"{TASK_NAME[task]}: ROC",
            xlabel="False positive rate",
            ylabel="True positive rate",
        )
        ax[1, j].set(
            title=f"{TASK_NAME[task]}: precision-recall", xlabel="Recall", ylabel="Precision"
        )
        ax[0, j].legend(fontsize=7, loc="lower right")
        ax[1, j].legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "Test curves from scores averaged over 5 seeds (legend: AUROC or AUPRC of the averaged scores)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(FIG / "21_roc_pr.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(9, 6.4), sharex="col")
    for j, task in enumerate(TASKS):
        for model, net in main[1:]:
            k = f"{task}__{model}__{net}__clmbr64__"
            ks = [h for h in hist if h.startswith(k) and h.endswith("__-__0")]
            if not ks:
                continue
            h = hist[ks[0]]
            ax[0, j].plot(h["train_loss"], color=colors[model], lw=1.2, label=label[model])
            ax[1, j].plot(h["val_auroc"], color=colors[model], lw=1.2)
            ax[1, j].axvline(h["kept_epoch"], color=colors[model], ls=":", lw=0.8)
        ax[0, j].set(title=f"{TASK_NAME[task]}: training loss", ylabel="loss")
        ax[1, j].set(title=f"{TASK_NAME[task]}: validation AUROC", xlabel="epoch", ylabel="AUROC")
        ax[0, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "21_training_curves.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(8.6, 5.6))
    for j, task in enumerate(TASKS):
        y = T[task][0]
        c = cells[(cells.task == task) & (cells.input == "clmbr64") & (cells.tag == "")]
        for i, (model, net) in enumerate(
            [("mlp", "none"), ("sage", "honest"), ("trsage", "honest_tr")]
        ):
            g = c[(c.model == model) & (c.net == net)]
            if g.empty:
                continue
            s = np.mean([scores[key(r)] for r in g.itertuples()], axis=0)
            pred = s >= np.quantile(
                s, 1 - y.mean()
            )  # label-free: call the top prevalence share positive
            cm = confusion_matrix(y, pred)
            ax[j, i].imshow(cm, cmap="Blues")
            for (a, b), v in np.ndenumerate(cm):
                ax[j, i].text(b, a, str(v), ha="center", va="center", fontsize=9)
            ax[j, i].set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["pred -", "pred +"],
                yticklabels=["true -", "true +"],
            )
            ax[j, i].set_title(f"{TASK_NAME[task]}\n{label[model]}", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "21_confusion.png", dpi=170)
    plt.close(fig)
    print("wrote", out_csv, "rows", len(rows))


if __name__ == "__main__":
    main()
