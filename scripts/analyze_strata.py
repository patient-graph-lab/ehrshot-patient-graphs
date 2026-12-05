"""Does the effect of a patient network differ by sex or ethnicity? (held-out test patients)

For each task and each grouping variable (sex, ethnicity), the contrasts of the analysis plan are
recomputed on the test stays of each group, with the same seeds and the same two-level bootstrap
(seeds, and test patients resampled WITHIN each group). The headline quantity is the difference
between two groups' contrasts ("does it help one group more?"), with its own interval.

Reporting rules: a group is analysed only if it has at least 20 test patients (DATA_ACCESS.md) AND
at least 30 positive and 30 negative test stays (below that an AUROC is too unstable to compare).
Smaller groups are listed as "not analysed" with the reason and no further numbers.

Reads results/cloud/raw (local) and data/omop/person.csv; writes results/cloud/analysis/strata.csv.

Run: uv run python scripts/analyze_strata.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_cloud import POOLED, getter, load_all  # noqa: E402

from ehrgraph.data.derived import load_nodes  # noqa: E402
from ehrgraph.eval import cloud_analysis as C  # noqa: E402
from ehrgraph.eval.splits import make_splits  # noqa: E402
from ehrgraph.project import setup  # noqa: E402

SEX = {8507: "male", 8532: "female"}
ETH = {38003563: "hispanic or latino", 38003564: "not hispanic or latino"}
MIN_PATIENTS, MIN_EACH_CLASS = 20, 30
TASKS = ["guo_los", "new_hypertension"]
N_BOOT = 400

#: name -> (cell a, cell b, seeds) ; a cell is (model, net, input)
CONTRASTS = {
    "primary_sage_honest_tr_minus_mlp": (
        ("sage", "honest_tr", "clmbr64"),
        ("mlp", "none", "clmbr64"),
        20,
    ),
    "sage_honest_minus_mlp": (("sage", "honest", "clmbr64"), ("mlp", "none", "clmbr64"), 20),
    "link_route_sage_cheating_minus_honest_tr": (
        ("sage", "cheating", "clmbr64"),
        ("sage", "honest_tr", "clmbr64"),
        5,
    ),
    "own_diagnoses_mlp_leaky_minus_honest": (
        ("mlp", "none", "dx_leaky"),
        ("mlp", "none", "dx_honest"),
        5,
    ),
}
BUDGETS = [("pooled_5_to_50", POOLED), ("all", [0])]


def group_contrast(fa, fb, y, idx, seeds, budgets):
    return float(
        np.nanmean(
            [
                C.fast_auc(y[idx], fa(k, s)[idx]) - C.fast_auc(y[idx], fb(k, s)[idx])
                for s in seeds
                for k in budgets
            ]
        )
    )


def compare(fa, fb, y, groups_of, names, seeds, budgets, rng):
    """Contrast in each named group, and the difference between the first two, with bootstrap
    intervals: seeds resampled jointly, patients resampled within each group."""
    members = {n: np.flatnonzero(groups_of[n]) for n in names}
    pat = {n: np.unique(groups_of["patient"][members[n]]) for n in names}
    point = {n: group_contrast(fa, fb, y, members[n], seeds, budgets) for n in names}
    boots = {n: [] for n in names}
    diff = []
    for _ in range(N_BOOT):
        use = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]
        vals = {}
        for n in names:
            pick = rng.choice(pat[n], len(pat[n]))
            idx = np.concatenate([members[n][groups_of["patient"][members[n]] == q] for q in pick])
            vals[n] = group_contrast(fa, fb, y, idx, use, budgets)
            boots[n].append(vals[n])
        diff.append(vals[names[0]] - vals[names[1]])
    out = {}
    for n in names:
        lo, hi = np.percentile(boots[n], [2.5, 97.5])
        out[n] = (point[n], float(lo), float(hi))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    out["difference"] = (point[names[0]] - point[names[1]], float(lo), float(hi))
    return out


def main() -> None:
    p = setup()
    raw = p.root / "results" / "cloud" / "raw"
    scores = load_all(raw)
    person = pd.read_csv(
        p.root / "data" / "omop" / "person.csv",
        usecols=["person_id", "gender_concept_id", "ethnicity_concept_id"],
    ).set_index("person_id")
    rng = np.random.default_rng(0)
    rows = []
    for task in TASKS:
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        nodes = load_nodes(p.embeddings_dir(task))
        y = np.array([int(labels.loc[n]) for n in nodes])
        test = make_splits(nodes, y, seed=0, test_seed=0).test
        yt = y[test]
        pid = np.array([nodes[i][0] for i in test])
        attrs = {
            "sex": np.array(
                [SEX.get(int(person.loc[i, "gender_concept_id"]), "other/unknown") for i in pid]
            ),
            "ethnicity": np.array(
                [ETH.get(int(person.loc[i, "ethnicity_concept_id"]), "other/unknown") for i in pid]
            ),
        }
        for var, values in attrs.items():
            ok, skipped = [], []
            for g in sorted(set(values)):
                m = values == g
                n_pat, pos, neg = len(set(pid[m])), int(yt[m].sum()), int((1 - yt[m]).sum())
                row = {
                    "task": task,
                    "variable": var,
                    "group": g,
                    "n_patients": n_pat,
                    "n_positive": pos,
                    "n_negative": neg,
                }
                if n_pat < MIN_PATIENTS:
                    print(f"{task} {var} {g}: under {MIN_PATIENTS} patients, omitted entirely")
                    continue
                if pos < MIN_EACH_CLASS or neg < MIN_EACH_CLASS:
                    why = (
                        "under 20 patients"
                        if n_pat < MIN_PATIENTS
                        else "under 30 positive or negative stays"
                    )
                    skipped.append({**row, "contrast": "not analysed", "budgets": why})
                else:
                    ok.append(g)
                    rows.append({**row, "contrast": "group size", "budgets": ""})
            rows += skipped
            if len(ok) < 2:
                print(f"{task} {var}: fewer than two analysable groups ({ok}); no comparison made")
                continue
            groups_of = {g: values == g for g in ok}
            groups_of["patient"] = pid
            for cname, (a, b, n_seeds) in CONTRASTS.items():
                seeds = list(range(n_seeds))
                for bname, budgets in BUDGETS:
                    keys = [(task, *c, k, s) for c in (a, b) for k in budgets for s in seeds]
                    if not all(k in scores for k in keys):
                        continue
                    res = compare(
                        getter(scores, task, a),
                        getter(scores, task, b),
                        yt,
                        groups_of,
                        ok[:2],
                        seeds,
                        budgets,
                        rng,
                    )
                    for key, (mean, lo, hi) in res.items():
                        label = key if key != "difference" else f"{ok[0]} minus {ok[1]}"
                        rows.append(
                            {
                                "task": task,
                                "variable": var,
                                "group": label,
                                "contrast": cname,
                                "budgets": bname,
                                "mean": mean,
                                "lo": lo,
                                "hi": hi,
                            }
                        )
                    d = res["difference"]
                    print(
                        f"{task:17s} {var:10s} {cname:42s} {bname:15s} "
                        + "  ".join(f"{g}: {res[g][0]:+.3f}" for g in ok[:2])
                        + f"  | difference {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]",
                        flush=True,
                    )
    out = p.root / "results" / "cloud" / "analysis" / "strata.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
