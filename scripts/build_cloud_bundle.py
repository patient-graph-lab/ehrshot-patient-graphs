"""Pack the derived arrays a cloud (Colab GPU) run needs. Nothing else leaves the laptop.

No raw tables, no person ids, no dates, no sex, ethnicity, patient numbers or calendar years.
Stays are rows 0..n-1 in the saved order; each has only the integer RANK of its prediction time
(needed to build time-respecting links). Arrays are split into parts small enough
for the browser upload tool (under about 9 MB each, compressed), with a manifest of
SHA-256 hashes the runner checks first. The code that runs there is a separate small zip.

Output: data/cloud_bundle/ (gitignored): part_XX.npz, manifest.json, code.zip

Run: uv run python scripts/build_cloud_bundle.py
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
import zlib
from pathlib import Path

os.environ["EHRGRAPH_DEVICE"] = "cpu"  # the reference number must come from the CPU

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.feature_extraction.text import TfidfTransformer  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

from ehrgraph.data.derived import graph_path, load_graph, load_nodes  # noqa: E402
from ehrgraph.eval.splits import make_splits  # noqa: E402
from ehrgraph.gnn.experiment import features, load_bundle  # noqa: E402
from ehrgraph.gnn.node_features import tfidf_svd_block  # noqa: E402
from ehrgraph.gnn.train import fit_predict, metrics  # noqa: E402
from ehrgraph.graphs.similarity import (  # noqa: E402
    build_similarity_graph,
    mutual_knn,
    top_k_sparsify,
)
from ehrgraph.graphs.vectorize import build_node_vectors  # noqa: E402
from ehrgraph.project import setup  # noqa: E402

TASKS = ["guo_los", "new_hypertension"]
SEEDS = range(5)
PART_LIMIT = 8_500_000  # compressed bytes per part
VARIANTS = [
    "k10_mutual", "k5_mutual", "k20_mutual", "k50_mutual", "k5_union", "k10_union",
    "k20_union", "k50_union", "count_k10_mutual", "countnorm_k10_mutual", "pervisit_k10_mutual",
]  # fmt: skip
WINDOWS = (30, 90, 365)  # days of the future let into the honest network (0 = honest)


def packed_size(a: np.ndarray) -> int:
    return len(zlib.compress(np.ascontiguousarray(a).tobytes(), 1))


def split_rows(key: str, a: np.ndarray) -> dict[str, np.ndarray]:
    """Cut a big array into row chunks that each fit in one part."""
    if a.ndim < 1 or packed_size(a) <= PART_LIMIT * 0.8:
        return {key: a}
    n = int(np.ceil(packed_size(a) / (PART_LIMIT * 0.8)))
    return {f"{key}#{i}": c for i, c in enumerate(np.array_split(a, n, axis=0))}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = setup()
    out = p.home / "cloud_bundle"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        f.unlink()
    arrays: dict[str, np.ndarray] = {}
    info: dict = {}
    db = p.diagnoses
    for task in TASKS:
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        b = load_bundle(p, task, labels)
        nodes, y = b["nodes"], b["y"]
        trank = pd.Series([pd.Timestamp(n[1]) for n in nodes]).rank(method="dense").astype(np.int32)
        arrays |= {f"{task}|y": y.astype(np.int8), f"{task}|trank": trank.to_numpy()}
        ref = make_splits(nodes, y, seed=0, test_seed=0)
        for s in SEEDS:
            sp = make_splits(nodes, y, seed=s, test_seed=0)
            assert (sp.test == ref.test).all(), "test patients must not change with the seed"
            for k, (tr, va) in enumerate(sp.folds):
                arrays[f"{task}|tr_{s}_{k}"] = tr.astype(np.int32)
                arrays[f"{task}|va_{s}_{k}"] = va.astype(np.int32)
        test, dev = ref.test, ref.dev
        arrays[f"{task}|test"] = test.astype(np.int32)
        honest, leaky = b["blocks"]["honest"], b["blocks"]["leaky"]
        arrays[f"{task}|dx_honest"] = honest["dx_svd"].values.astype(np.float32)
        arrays[f"{task}|dx_leaky"] = leaky["dx_svd"].values.astype(np.float32)
        full = honest["clmbr"].values
        arrays[f"{task}|clmbr"] = full.astype(np.float32)
        c64 = features(honest, "clmbr64")
        arrays[f"{task}|clmbr64"] = c64
        pca = PCA(64, random_state=0).fit(full[dev])  # development stays only
        arrays[f"{task}|clmbr64_dev"] = pca.transform(full).astype(np.float32)
        for cond, graph in (("honest", "safe"), ("leaky", "leaky"), ("random", "null")):
            e = load_graph(graph_path(p.home, task, graph))
            arrays[f"{task}|g|primary|{cond}"] = np.vstack([e["src"], e["dst"]]).astype(np.int32)
            arrays[f"{task}|g|primary|{cond}|sp"] = e["same_patient"].astype(np.int8)
            for v in VARIANTS:
                ev = load_graph(p.home / "graphs" / task / "variants" / f"{v}_{cond}.npz")
                arrays[f"{task}|g|{v}|{cond}"] = np.vstack([ev["src"], ev["dst"]]).astype(np.int32)
        assert load_nodes(p.embeddings_dir(task)) == nodes

        # leak windows: honest vectors plus d days of the future (links and diagnosis summary)
        for d in WINDOWS:
            m, _, codes = build_node_vectors(db, nodes, "condition", True, leak_days=d)
            g = build_similarity_graph(m, nodes, k=10, mutual=True)
            idx = {n: i for i, n in enumerate(nodes)}
            ed = np.array([(idx[a], idx[c]) for a, c in g.edges], dtype=np.int32).reshape(-1, 2)
            both = np.concatenate([ed, ed[:, ::-1]])
            arrays[f"{task}|g|w{d}|honest"] = both.T.astype(np.int32)
            arrays[f"{task}|dxw{d}"] = tfidf_svd_block(m, codes, 64, 0).values.astype(np.float32)
            print(f"  {task} window {d}: {len(both)} directed links", flush=True)

        # inductive graphs from development stays only (idf, neighbours, and mutuality all dev-only)
        m = build_node_vectors(db, nodes, "condition", True)[0].tocsr()
        tf = TfidfTransformer(norm="l2").fit(m[dev])
        xd, xt = tf.transform(m[dev]), tf.transform(m[test])
        sim = cosine_similarity(xd, dense_output=False).tocsr()
        sim.setdiag(0)
        sim.eliminate_zeros()
        adj = mutual_knn(top_k_sparsify(sim, 10)).tocoo()
        arrays[f"{task}|g|ind|dev"] = np.vstack([dev[adj.row], dev[adj.col]]).astype(np.int32)
        top = top_k_sparsify(cosine_similarity(xt, xd, dense_output=False).tocsr(), 10).tocoo()
        arrays[f"{task}|g|ind|test_in"] = np.vstack([dev[top.col], test[top.row]]).astype(np.int32)

        info[task] = {"n": len(nodes), "prevalence": float(y.mean()), "n_test": int(len(test))}
        # laptop CPU reference numbers for the cloud smoke test: fold 0, 20 labels per class
        from ehrgraph.gnn.fewshot import sample_k_shot

        tr, va = ref.folds[0]
        sub = sample_k_shot(y, tr, 20, seed=0)
        ei = arrays[f"{task}|g|primary|honest"].astype(np.int64)
        for name in ("gcn", "lr"):
            sc = fit_predict(name, c64, y, ei, sub, 0, scale_idx=tr)
            info[task][f"smoke_ref_{name}"] = metrics(y[va], sc[va], float(y[sub].mean()))["auroc"]
        print(task, info[task], flush=True)

    flat = {}
    for k, a in arrays.items():
        flat |= split_rows(k, a)
    parts: list[dict] = []
    cur: dict[str, np.ndarray] = {}
    cur_size = 0
    for k in sorted(flat, key=lambda z: -packed_size(flat[z])):
        sz = packed_size(flat[k])
        if cur and cur_size + sz > PART_LIMIT:
            parts.append(cur)
            cur, cur_size = {}, 0
        cur[k] = flat[k]
        cur_size += sz
    if cur:
        parts.append(cur)
    manifest = {
        "parts": [],
        "arrays": {},
        "info": info,
        "seeds": list(SEEDS),
        "variants": VARIANTS,
        "windows": list(WINDOWS),
    }
    for i, part in enumerate(parts):
        path = out / f"part_{i:02d}.npz"
        np.savez_compressed(path, **{k.replace("|", "__"): v for k, v in part.items()})
        manifest["parts"].append(
            {"file": path.name, "sha256": sha(path), "bytes": path.stat().st_size}
        )
        for k, v in part.items():
            manifest["arrays"][k] = {
                "part": path.name,
                "shape": list(v.shape),
                "dtype": str(v.dtype),
            }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    root = Path(__file__).resolve().parent.parent
    with zipfile.ZipFile(out / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(root / "src/ehrgraph/__init__.py", "ehrgraph/__init__.py")
        for f in ("models", "train", "fewshot"):
            z.write(root / f"src/ehrgraph/gnn/{f}.py", f"ehrgraph/gnn/{f}.py")
        z.write(root / "scripts/cloud/runner.py", "runner.py")
    for f in sorted(out.glob("*")):
        print(f"{f.name:20s} {f.stat().st_size / 1e6:6.2f} MB")
    print(f"{len(parts)} parts, {sum(x['bytes'] for x in manifest['parts']) / 1e6:.1f} MB total")


if __name__ == "__main__":
    main()
