from datetime import datetime

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gensim")  # the gnn extra; CI installs only the dev extra

from ehrgraph.data.derived import list_blocks, load_block, load_nodes, save_block, save_nodes
from ehrgraph.gnn.node_features import FeatureBlock


def test_nodes_roundtrip(tmp_path):
    nodes = [(1, datetime(2020, 1, 2, 23, 59)), (7, datetime(2015, 5, 6, 23, 59))]
    save_nodes(tmp_path, nodes)
    back = load_nodes(tmp_path)
    assert [n[0] for n in back] == [1, 7]
    assert [pd.Timestamp(n[1]) for n in back] == [pd.Timestamp(n[1]) for n in nodes]


def test_block_roundtrip_and_listing(tmp_path):
    b = FeatureBlock("n2v", np.arange(6, dtype=np.float32).reshape(3, 2), ["a", "b"], scale=False)
    save_block(tmp_path, "honest", b)
    save_block(tmp_path, "leaky", FeatureBlock("sgc", np.zeros((3, 1)), ["c"]))
    got = load_block(tmp_path, "honest", "n2v")
    assert np.array_equal(got.values, b.values)
    assert got.columns == ["a", "b"] and got.scale is False
    assert list_blocks(tmp_path) == {"honest": ["n2v"], "leaky": ["sgc"]}


def test_rejects_unknown_condition(tmp_path):
    with pytest.raises(ValueError):
        save_block(tmp_path, "cheating", FeatureBlock("x", np.zeros((1, 1)), ["a"]))
