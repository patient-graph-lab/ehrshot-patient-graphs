from datetime import datetime

import numpy as np

from ehrgraph.data.clmbr_export import subset_clmbr


def _obj():
    t = datetime(2020, 1, 1)
    return {
        "patient_ids": np.array([1, 1, 2, 3]),
        "labeling_time": np.array([t, datetime(2021, 1, 1), t, t], dtype="datetime64[ns]"),
        "data_matrix": np.arange(8, dtype=np.float64).reshape(4, 2),
    }


def test_subset_keeps_only_requested_pairs_in_order():
    import pandas as pd

    obj = _obj()
    keep = {(1, pd.Timestamp("2021-01-01")), (3, pd.Timestamp("2020-01-01"))}
    sub = subset_clmbr(obj, keep)
    assert sub["patient_ids"].tolist() == [1, 3]
    assert sub["data_matrix"].tolist() == [[2.0, 3.0], [6.0, 7.0]]
    assert sub["data_matrix"].dtype == np.float32


def test_subset_empty_keep_gives_empty_arrays():
    sub = subset_clmbr(_obj(), set())
    assert len(sub["patient_ids"]) == 0 and sub["data_matrix"].shape == (0, 2)


def test_subset_matches_loader_format():
    sub = subset_clmbr(_obj(), set())
    assert set(sub) == {"patient_ids", "labeling_time", "data_matrix"}
