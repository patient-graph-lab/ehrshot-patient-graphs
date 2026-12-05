"""Remaining Project 2 analyses, on the held-out test set (local CPU; same protocol as phase 10).

kinds: weight (cosine-weighted vs unweighted links), scale (smaller patient subsets), comorb
(diagnoses + a Charlson-style comorbidity block), struct (degree, PageRank, clustering from the
development graph only), bip (bipartite stay-diagnosis graph). Early stopping on validation AUROC,
two settings per model (chosen on validation in the analysis), seeds 0-4. Writes results/extra/*.csv.

Run: uv run python scripts/phase11_extra.py PART   (PART 0..11, see PARTS)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "cloud"))
from runner import Data  # noqa: E402

from ehrgraph.data.derived import load_nodes  # noqa: E402
from ehrgraph.gnn import train  # noqa: E402
from ehrgraph.graphs.vectorize import build_node_vectors  # noqa: E402
from ehrgraph.project import setup  # noqa: E402

TASKS = ["guo_los", "new_hypertension"]
SEEDS = [0, 1, 2, 3, 4]
CFGS = {"A": {"dropout": 0.5, "weight_decay": 5e-4}, "B": {"dropout": 0.2, "weight_decay": 1e-2}}
OUT = Path("results/extra")
# part -> (kind, task, model subset)
PARTS = {
    0: ("weight", 0, None),
    1: ("weight", 1, None),
    2: ("scale", 0, None),
    3: ("scale", 1, None),
    4: ("comorb", 0, None),
    5: ("comorb", 1, None),
    6: ("struct", 0, None),
    7: ("struct", 1, None),
    8: ("bip", 0, "sage"),
    9: ("bip", 1, "sage"),
    10: ("bip", 0, "gcn"),
    11: ("bip", 1, "gcn"),
}
# Charlson-style groups, matched on concept names (a coarse proxy, not the validated ICD mapping)
CHARLSON = {
    "mi": r"myocardial infarction",
    "chf": r"heart failure",
    "pvd": r"peripheral (vascular|arterial)",
    "cvd": r"cerebrovascular|stroke|cerebral infarction",
    "dementia": r"dementia|alzheimer",
    "copd": r"chronic obstructive|emphysema|chronic bronchitis",
    "ctd": r"rheumat|lupus",
    "ulcer": r"peptic ulcer|gastric ulcer",
    "liver": r"cirrhosis|hepatitis|liver disease|hepatic",
    "diabetes": r"diabetes",
    "renal": r"chronic kidney|renal failure|end.stage renal|nephropathy",
    "cancer": r"malignant|carcinoma|neoplasm|leukemia|lymphoma",
    "mets": r"secondary malignant|metasta",
    "hiv": r"hiv|acquired immunodeficiency",
    "hemi": r"hemiplegia|paraplegia",
}


def cosine_weights(x, ei):
    xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return np.clip((xn[ei[0]] * xn[ei[1]]).sum(1), 0, 1).astype(np.float32)


def comorbidity_block(p, task, nodes):
    m, _, codes = build_node_vectors(p.diagnoses, nodes, "condition", True)
    ids = [int(c.split("/")[1]) for c in codes]
    names = {}
    for ch in pd.read_csv(
        p.home / "full_release/femr/logs/omop_dir/concept.csv",
        usecols=["concept_id", "concept_name"],
        chunksize=500000,
    ):
        hit = ch[ch.concept_id.isin(ids)]
        names |= dict(zip(hit.concept_id, hit.concept_name.str.lower(), strict=True))
    m = (m > 0).astype(np.float32).tocsr()
    cols = []
    for pat in CHARLSON.values():
        flag = np.array([bool(re.search(pat, names.get(i, ""))) for i in ids], dtype=np.float32)
        cols.append(np.asarray((m @ flag) > 0).ravel().astype(np.float32))
    flags = np.stack(cols, 1)
    n_dx = np.log1p(np.asarray(m.sum(1)).ravel())[:, None].astype(np.float32)
    # the 15 rare binary flags blow up when standardised on a small sample, so only their count
    # (a Charlson-style burden) and the log number of conditions enter the model
    return np.c_[flags.sum(1, keepdims=True), n_dx].astype(np.float32), m


def struct_block(ei, n, dev):
    """Degree, PageRank, clustering from the DEVELOPMENT graph only (never test links or labels).
    A test stay gets its degree to development stays and the mean PageRank/clustering of those."""
    und = ei[:, ei[0] < ei[1]]
    isdev = np.zeros(n, bool)
    isdev[dev] = True
    ed = und[:, isdev[und[0]] & isdev[und[1]]]
    g = nx.Graph()
    g.add_nodes_from(dev.tolist())
    g.add_edges_from(ed.T.tolist())
    pr, cl = nx.pagerank(g), nx.clustering(g)
    f = np.zeros((n, 4), np.float32)
    nbr = [[] for _ in range(n)]
    for a, b in und.T.tolist():
        if isdev[a]:
            nbr[b].append(a)
        if isdev[b]:
            nbr[a].append(b)
    for i in range(n):
        if isdev[i]:
            d = [j for j in nbr[i] if isdev[j]]
            f[i] = [
                np.log1p(len(d)),
                pr[i] * n,
                cl[i],
                np.mean([g.degree(j) for j in d]) if d else 0,
            ]
        else:
            d = nbr[i]
            f[i] = [
                np.log1p(len(d)),
                np.mean([pr[j] for j in d]) * n if d else 0,
                np.mean([cl[j] for j in d]) if d else 0,
                np.mean([g.degree(j) for j in d]) if d else 0,
            ]
    return f


def run(part):
    kind, ti, sub = PARTS[part]
    task = TASKS[ti]
    p = setup()
    d = Data(p.home / "cloud_bundle")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"part{part}.csv"
    done = (
        set(
            map(
                tuple,
                pd.read_csv(path)[["tag", "model", "net", "input", "cfg", "seed"]]
                .astype(str)
                .values,
            )
        )
        if path.exists()
        else set()
    )
    nodes = load_nodes(p.embeddings_dir(task))
    y, trank, test, dev = d.get(task, "y"), d.get(task, "trank"), d.get(task, "test"), d.dev(task)
    n = len(y)
    clm, dxh = d.get(task, "clmbr64"), d.get(task, "dx_honest")
    pid = np.array([int(a) for a, _ in nodes])
    jobs = []  # (tag, model, net, input, extras)
    feats = {"clmbr64": clm, "dx_honest": dxh}
    if kind == "weight":
        for model, net in (("gcn", "honest"), ("gcn", "honest_tr"), ("trsage", "honest_tr")):
            for w in ("unweighted", "cosine"):
                jobs.append((w, model, net, "clmbr64", {}))
    elif kind == "scale":
        for frac in (0.25, 0.5):
            for model, net in (
                ("mlp", "none"),
                ("gcn", "honest"),
                ("sage", "honest"),
                ("trsage", "honest_tr"),
            ):
                jobs.append((f"frac{frac}", model, net, "clmbr64", {"frac": frac}))
    elif kind == "comorb":
        blk, _ = comorbidity_block(p, task, nodes)
        feats["dx_comorb"] = np.c_[dxh, blk]
        feats["clmbr_comorb"] = np.c_[clm, blk]
        for inp in ("dx_comorb", "clmbr_comorb"):
            for model, net in (
                ("lr", "none"),
                ("mlp", "none"),
                ("sage", "honest"),
                ("trsage", "honest_tr"),
            ):
                jobs.append(("", model, net, inp, {}))
    elif kind == "struct":
        sb = struct_block(d.net(task, "honest", 0), n, dev)
        feats["dx_struct"] = np.c_[dxh, sb]
        feats["clmbr_struct"] = np.c_[clm, sb]
        for inp in ("dx_struct", "clmbr_struct"):
            for model, net in (
                ("lr", "none"),
                ("mlp", "none"),
                ("sage", "honest"),
                ("trsage", "honest_tr"),
            ):
                jobs.append(("", model, net, inp, {}))
    else:
        _, m = comorbidity_block_stub(p, nodes)
        keep = np.asarray(m.sum(0)).ravel() >= 5
        m = m[:, keep].tocoo()
        nc = int(keep.sum())
        src, dst = m.row, n + m.col
        bip = np.vstack([np.r_[src, dst], np.r_[dst, src]]).astype(np.int64)
        xb = np.vstack([clm, np.tile(clm[dev].mean(0), (nc, 1))]).astype(np.float32)
        feats["bip"] = xb
        yb = np.r_[y, np.zeros(nc, y.dtype)]
        jobs.append(("bipartite", sub, "bipartite", "bip", {"y": yb, "ei": bip}))
    rows = []
    for tag, model, net, inp, ex in jobs:
        for cfg, hp0 in CFGS.items():
            for s in SEEDS:
                if (tag, model, net, inp, cfg, str(s)) in done:
                    continue
                tr, va = d.get(task, f"tr_{s}_0"), d.get(task, f"va_{s}_0")
                te, yy, x = test, ex.get("y", y), feats[inp]
                ei = ex["ei"] if "ei" in ex else d.net(task, "honest" if net == "none" else net, s)
                gap = ew = None
                if "frac" in ex:
                    rng = np.random.default_rng(s)
                    pats = np.unique(pid)
                    kp = set(rng.choice(pats, int(len(pats) * ex["frac"]), replace=False).tolist())
                    keepn = np.array([q in kp for q in pid])
                    new = -np.ones(n, np.int64)
                    new[keepn] = np.arange(keepn.sum())
                    ok = keepn[ei[0]] & keepn[ei[1]]
                    ei = new[ei[:, ok]]
                    tr, va, te = (new[a[keepn[a]]] for a in (tr, va, test))
                    x, yy, tk = x[keepn], y[keepn], trank[keepn]
                    dv = new[np.intersect1d(dev, np.where(keepn)[0])]
                else:
                    tk, dv = trank, dev
                if model.startswith("trsage"):
                    gap = (tk[ei[1]] - tk[ei[0]]).astype(np.float32)
                    assert (gap >= 0).all()
                if tag == "cosine":
                    ew = cosine_weights(feats["dx_honest"], ei)
                sc, h = train.fit_early_stop(
                    model,
                    x,
                    yy,
                    ei,
                    tr,
                    va,
                    seed=s,
                    scale_idx=dv,
                    hp=dict(hp0),
                    edge_gap=gap,
                    edge_weight=ew,
                )
                rows.append(
                    dict(
                        task=task,
                        tag=tag,
                        model=model,
                        net=net,
                        input=inp,
                        cfg=cfg,
                        seed=s,
                        val_auroc=max(h["val_auroc"]),
                        kept_epoch=h["kept_epoch"],
                        auroc=roc_auc_score(yy[te], sc[te]),
                        auprc=average_precision_score(yy[te], sc[te]),
                        n_test=len(te),
                    )
                )
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
        rows = []
        print(part, tag, model, net, inp, "done", flush=True)


def comorbidity_block_stub(p, nodes):
    m, _, _ = build_node_vectors(p.diagnoses, nodes, "condition", True)
    return None, (m > 0).astype(np.float32).tocsr()


if __name__ == "__main__":
    run(int(sys.argv[1]))
