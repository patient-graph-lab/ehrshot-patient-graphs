"""Make Stanford's CLMBR fingerprints usable with the course's trimmed OMOP tables.

The trimmed tables carry no fingerprints. Someone with their OWN approved copy
of the full EHRSHOT release can write the fingerprints for the stays this
project uses into `data/clmbr/clmbr_features.pkl`, in exactly the format of the
release's `features/clmbr_features.pkl` (dict with `patient_ids`,
`labeling_time`, `data_matrix`). Everything that already reads that file
(`load_clmbr_features`, `task_graphs_from_labels(clmbr_path=...)`) then works on
the trimmed data with no other change.

Rules (DATA_ACCESS.md): the output is patient-level data derived from the full
release. It stays on the machine of the person who generated it, is gitignored
(`data/**`, `*.pkl`), is checked by the data-guard hook, and is NEVER shared:
a teammate without their own full-release approval must not receive it.
Nothing in this module prints or returns patient rows.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

FILENAME = "clmbr_features.pkl"


def official_keys(assets: Path, tasks: list[str], person_ids: set[int]) -> set[tuple]:
    """(patient_id, prediction_time) pairs of Stanford's labelled examples for
    `tasks`, restricted to patients present in the trimmed tables."""
    keys: set[tuple] = set()
    for task in tasks:
        df = pd.read_csv(
            Path(assets) / "benchmark" / task / "labeled_patients.csv",
            parse_dates=["prediction_time"],
            usecols=["patient_id", "prediction_time"],
        )
        df = df[df["patient_id"].isin(person_ids)]
        keys |= set(zip(df["patient_id"], df["prediction_time"], strict=True))
    return keys


def subset_clmbr(obj: dict, keep: set[tuple]) -> dict:
    """The same dict format, restricted to the rows whose (patient_id,
    labeling_time) is in `keep`. Row order is preserved; the matrix is stored
    as float32 to halve the file."""
    pairs = list(zip(obj["patient_ids"], obj["labeling_time"], strict=True))
    rows = np.array([i for i, k in enumerate(pairs) if k in keep], dtype=np.int64)
    return {
        "patient_ids": np.asarray(obj["patient_ids"])[rows],
        "labeling_time": np.asarray(obj["labeling_time"])[rows],
        "data_matrix": np.asarray(obj["data_matrix"], dtype=np.float32)[rows],
    }


def export_for_trimmed(assets: Path, trimmed_root: Path, out: Path, tasks: list[str]) -> dict:
    """Write the fingerprints for `tasks` to `out` (normally
    data/clmbr/clmbr_features.pkl). Returns aggregate counts only."""
    person_ids = {int(p) for p in pd.read_csv(Path(trimmed_root) / "person.csv")["person_id"]}
    keep = official_keys(assets, tasks, person_ids)
    with open(Path(assets) / "features" / "clmbr_features.pkl", "rb") as f:
        obj = pickle.load(f)
    sub = subset_clmbr(obj, keep)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(sub, f, protocol=pickle.HIGHEST_PROTOCOL)
    return {
        "rows_in_release": len(obj["patient_ids"]),
        "rows_requested": len(keep),
        "rows_written": len(sub["patient_ids"]),
        "dim": int(sub["data_matrix"].shape[1]),
        "mb": round(out.stat().st_size / 1e6, 1),
    }
