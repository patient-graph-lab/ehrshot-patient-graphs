"""Recompute the laptop CPU reference numbers for the cloud smoke test and patch manifest.json.

Full labels, fold 0, CLMBR 64, honest network: logistic regression and GCN. The manifest's part
hashes are unaffected (only the `info` section changes).

Run (after scripts/build_cloud_bundle.py): uv run python scripts/cloud/patch_smoke_ref.py
"""

from __future__ import annotations

import json
import os

os.environ["EHRGRAPH_DEVICE"] = "cpu"

import numpy as np  # noqa: E402

from ehrgraph.data.derived import graph_path, load_graph  # noqa: E402
from ehrgraph.eval.splits import make_splits  # noqa: E402
from ehrgraph.gnn.experiment import features, load_bundle  # noqa: E402
from ehrgraph.gnn.train import fit_predict, metrics  # noqa: E402
from ehrgraph.project import setup  # noqa: E402


def main() -> None:
    p = setup()
    path = p.home / "cloud_bundle" / "manifest.json"
    manifest = json.loads(path.read_text())
    for task in ("guo_los", "new_hypertension"):
        labels = p.labels(task).set_index(["patient_id", "prediction_time"])["value"]
        b = load_bundle(p, task, labels)
        y = b["y"]
        x = features(b["blocks"]["honest"], "clmbr64")
        e = load_graph(graph_path(p.home, task, "safe"))
        ei = np.vstack([e["src"], e["dst"]]).astype(np.int64)
        tr, va = make_splits(b["nodes"], y, seed=0, test_seed=0).folds[0]
        for name in ("lr", "gcn"):
            s = fit_predict(name, x, y, ei, np.sort(tr), 0, scale_idx=tr)
            auc = metrics(y[va], s[va], float(y[tr].mean()))["auroc"]
            manifest["info"][task][f"smoke_ref_{name}"] = auc
        print(task, {k: round(v, 4) for k, v in manifest["info"][task].items() if "smoke" in k})
    path.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
