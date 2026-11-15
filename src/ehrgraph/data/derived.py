"""Where derived files live, and how to save and load them.

Layout under the repo's gitignored `data/` folder (see data/README.md):

  data/omop/                       the course's trimmed OMOP tables (inputs only)
  data/clmbr/clmbr_features.pkl    CLMBR fingerprints for the trimmed stays
  data/full_release/               link to your full EHRSHOT release (optional)
  data/splits/<task>_seed<k>.npz   patient-level splits
  data/embeddings/<task>/nodes.npz           the stay order every block aligns to
  data/embeddings/<task>/<condition>/<method>.npz   one embedding block each

Everything here is patient-level or derived from patient-level data: local
only, never committed, never shared (DATA_ACCESS.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CONDITIONS = ("honest", "leaky", "random")


def save_nodes(directory: Path, nodes: list) -> Path:
    """Write the stay order (patient_id, prediction_time) that blocks align to."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "nodes.npz"
    np.savez(
        path,
        patient_id=np.array([n[0] for n in nodes], dtype=np.int64),
        prediction_time=np.array([np.datetime64(n[1], "ns") for n in nodes]),
    )
    return path


def load_nodes(directory: Path) -> list:
    import pandas as pd

    z = np.load(Path(directory) / "nodes.npz")
    times = pd.to_datetime(z["prediction_time"])
    return list(zip((int(p) for p in z["patient_id"]), times, strict=True))


def save_block(directory: Path, condition: str, block) -> Path:
    """Write one FeatureBlock to <directory>/<condition>/<block.name>.npz."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    out = Path(directory) / condition
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{block.name}.npz"
    np.savez_compressed(
        path,
        values=np.asarray(block.values, dtype=np.float32),
        columns=np.array(block.columns),
        scale=np.array(bool(block.scale)),
    )
    return path


def load_block(directory: Path, condition: str, method: str):
    """Read a block back as a FeatureBlock (rows follow load_nodes order)."""
    from ehrgraph.gnn.node_features import FeatureBlock

    z = np.load(Path(directory) / condition / f"{method}.npz")
    return FeatureBlock(method, z["values"], [str(c) for c in z["columns"]], bool(z["scale"]))


def list_blocks(directory: Path) -> dict:
    """{condition: [method, ...]} for what is saved under `directory`."""
    root = Path(directory)
    return {
        c: sorted(p.stem for p in (root / c).glob("*.npz"))
        for c in CONDITIONS
        if (root / c).exists()
    }
