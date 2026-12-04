"""Everything the Project 2 description asks for beyond the cloud run, on the held-out test set.

Same split protocol for every model: for seed s, the development fold (tr_s_0, va_s_0) trains the
model with EARLY STOPPING on the validation AUROC; the fixed test patients are scored once at the
kept epoch. Models: logistic regression, MLP (no-links twin), GCN, GraphSAGE, GAT and our proposed
TR-SAGE (time-respecting, recency-weighted, gated GraphSAGE). Two settings per model (dropout 0.5 and
weight decay 5e-4, or dropout 0.2 and weight decay 1e-2) are tried and chosen by validation AUROC
in the analysis. Ablations: depth, aggregator, attention heads, TR-SAGE gate and decay, input features.

Local only. Writes results/req/<part>.csv (+ scores npz, + histories json). Per-stay scores are not
committed. Run: uv run python scripts/phase10_requirements.py PART   (PART in 0..N-1, see PARTS)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "cloud"))
from runner import Data  # noqa: E402

from ehrgraph.data.derived import load_nodes  # noqa: E402
from ehrgraph.gnn import train  # noqa: E402
from ehrgraph.project import setup  # noqa: E402

TASKS = ["guo_los", "new_hypertension"]
SEEDS = [0, 1, 2, 3, 4]
CFGS = {"A": {"dropout": 0.5, "weight_decay": 5e-4}, "B": {"dropout": 0.2, "weight_decay": 1e-2}}
OUT = Path("results/req")

# (model, net, input, hp extras, tag) ; the net decides which links and whether time gaps are used
CORE = [("lr", "none", "x"), ("mlp", "none", "x")]
CORE += [(m, n, "x") for m in ("gcn", "sage", "gat") for n in ("honest", "honest_tr", "random")]
CORE += [("trsage", "honest_tr", "x"), ("trsage", "random_tr", "x")]
ABL = [  # model ablations at the default setting A only; "x" = CLMBR 64
    ("sage", "honest", "x", {"layers": 1}, "layers1"),
    ("sage", "honest", "x", {"layers": 3}, "layers3"),
    ("gcn", "honest", "x", {"layers": 1}, "layers1"),
    ("gcn", "honest", "x", {"layers": 3}, "layers3"),
    ("sage", "honest", "x", {"aggr": "max"}, "aggr_max"),
    ("sage", "honest", "x", {"aggr": "add"}, "aggr_sum"),
    ("gat", "honest", "x", {"heads": 1}, "heads1"),
    ("gat", "honest", "x", {"heads": 2}, "heads2"),
    ("gat", "honest", "x", {"heads": 8}, "heads8"),
    ("trsage_nogate", "honest_tr", "x", {}, "nogate"),
    ("trsage_nodecay", "honest_tr", "x", {}, "nodecay"),
]
INPUTS = ["clmbr64", "dx_honest", "dx_demo", "dx_clmbr"]
FEAT_MODELS = [("lr", "none"), ("mlp", "none"), ("sage", "honest"), ("trsage", "honest_tr")]
# parts: 0-3 core grid for clmbr64 (by task and half), 4-5 ablations, 6-7 feature sets
PARTS = 12  # 8-9: CLMBR PCA refit on development stays only; 10-11: diagnoses + context block


def demo_block(p, task, nodes):
    person = pd.read_csv(
        p.home / "omop" / "person.csv", usecols=["person_id", "gender_concept_id", "year_of_birth"]
    ).set_index("person_id")
    age = np.array(
        [pd.Timestamp(n[1]).year - int(person.loc[int(n[0]), "year_of_birth"]) for n in nodes],
        dtype=np.float32,
    )
    sex = np.array([float(person.loc[int(n[0]), "gender_concept_id"] == 8532) for n in nodes])
    return np.c_[age, sex].astype(np.float32)


def ctx_block(p, task, nodes):
    """Age, sex and prior use from records before the prediction time (no labels, no future)."""
    demo = demo_block(p, task, nodes)
    when = {}
    for i, (pid, t) in enumerate(nodes):
        when.setdefault(int(pid), []).append((pd.Timestamp(t), i))
    prior = np.zeros((len(nodes), 3), dtype=np.float32)
    for lst in when.values():
        lst.sort()
        for j, (t, i) in enumerate(lst):
            earlier = [u for u, _ in lst[:j]]
            prior[i, 0] = len(earlier)
            prior[i, 1] = sum((t - u).days <= 365 for u in earlier)
            prior[i, 2] = min((t - earlier[-1]).days, 3650) if earlier else 3650
    prior[:, 0] = np.log1p(prior[:, 0])
    return np.c_[demo, prior]


def run_part(part: int) -> None:
    p = setup()
    data = Data(p.home / "cloud_bundle")
    OUT.mkdir(parents=True, exist_ok=True)
    task = TASKS[part % 2]
    kind = ["core0", "core1", "abl", "feat", "dev", "ctx"][part // 2]
    path = OUT / f"part{part}.csv"
    done = set()
    if path.exists():
        d = pd.read_csv(path)
        done = set(zip(d.model, d.net, d.input, d.cfg, d.tag, d.seed, strict=True))
    nodes = load_nodes(p.embeddings_dir(task))
    y, trank = data.get(task, "y"), data.get(task, "trank")
    test, dev = data.get(task, "test"), data.dev(task)
    feats = {
        "clmbr64": data.get(task, "clmbr64"),
        "dx_honest": data.get(task, "dx_honest"),
    }
    feats["dx_demo"] = np.c_[feats["dx_honest"], demo_block(p, task, nodes)]
    feats["dx_clmbr"] = np.c_[feats["dx_honest"], feats["clmbr64"]]
    feats["clmbr64_dev"] = data.get(task, "clmbr64_dev")
    feats["dx_ctx"] = np.c_[feats["dx_honest"], ctx_block(p, task, nodes)]
    jobs = []
    if kind in ("core0", "core1"):
        half = CORE[: len(CORE) // 2] if kind == "core0" else CORE[len(CORE) // 2 :]
        jobs = [(m, n, "clmbr64", {}, "", c) for m, n, _ in half for c in CFGS]
    elif kind == "abl":
        jobs = [(m, n, "clmbr64", hp, tag, "A") for m, n, _, hp, tag in ABL]
    elif kind == "dev":
        main6 = [
            ("lr", "none"),
            ("mlp", "none"),
            ("gcn", "honest"),
            ("sage", "honest"),
            ("gat", "honest"),
            ("trsage", "honest_tr"),
        ]
        jobs = [(m, n, "clmbr64_dev", {}, "", c) for m, n in main6 for c in CFGS]
    elif kind == "ctx":
        jobs = [(m, n, "dx_ctx", {}, "", c) for m, n in FEAT_MODELS for c in CFGS]
    else:
        jobs = [(m, n, i, {}, "", c) for i in INPUTS[1:] for m, n in FEAT_MODELS for c in CFGS]
        jobs += [(m, n, "dx_honest", {}, "", c) for m, n in FEAT_MODELS for c in CFGS]
    rows, scores, hists = [], {}, {}
    for model, net, inp, hp_extra, tag, cfg in jobs:
        for s in SEEDS:
            if (model, net, inp, cfg, tag, s) in done:
                continue
            tr, va = data.get(task, f"tr_{s}_0"), data.get(task, f"va_{s}_0")
            if net in ("none", "honest", "honest_tr", "random", "random_tr", "cheating"):
                ei = data.net(task, "honest" if net == "none" else net, s)
            gap = None
            if model.startswith("trsage"):
                gap = (trank[ei[1]] - trank[ei[0]]).astype(np.float32)
                assert (gap >= 0).all(), "TR-SAGE needs earlier-to-later links"
            hp = {**CFGS[cfg], **hp_extra}
            sc, h = train.fit_early_stop(
                model, feats[inp], y, ei, tr, va, seed=s, scale_idx=dev, hp=hp, edge_gap=gap
            )
            from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415

            rows.append(
                dict(
                    task=task,
                    model=model,
                    net=net,
                    input=inp,
                    cfg=cfg,
                    tag=tag,
                    seed=s,
                    val_auroc=max(h["val_auroc"]),
                    kept_epoch=h["kept_epoch"],
                    epochs_run=len(h["val_auroc"]),
                    auroc=roc_auc_score(y[test], sc[test]),
                    auprc=average_precision_score(y[test], sc[test]),
                )
            )
            key = "__".join([task, model, net, inp, cfg, tag or "-", str(s)])
            scores[key] = sc[test].astype(np.float16)
            if s == 0:
                hists[key] = h
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
        rows = []
        print(part, model, net, inp, cfg, tag, "done", flush=True)
    if scores:
        np.savez_compressed(OUT / f"part{part}_scores_{len(list(OUT.glob('*.npz')))}.npz", **scores)
        (OUT / f"part{part}_hist_{len(list(OUT.glob('*.json')))}.json").write_text(
            json.dumps(hists)
        )


if __name__ == "__main__":
    run_part(int(sys.argv[1]))
