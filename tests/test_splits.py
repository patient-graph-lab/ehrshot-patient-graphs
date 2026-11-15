from datetime import datetime

import numpy as np
import pytest

from ehrgraph.eval.splits import Splits, assert_patient_disjoint, describe, make_splits


def _cohort(n_patients=400, seed=0):
    rng = np.random.default_rng(seed)
    nodes, y = [], []
    for p in range(n_patients):
        for s in range(rng.integers(1, 4)):  # 1-3 stays per patient
            nodes.append((p, datetime(2015 + s, 1 + p % 12, 1)))
            y.append(int(rng.random() < 0.1))
    return nodes, np.array(y)


def test_no_patient_crosses_partitions():
    nodes, y = _cohort()
    sp = make_splits(nodes, y, seed=3)
    assert_patient_disjoint(nodes, sp)  # raises if violated
    pid = np.array([n[0] for n in nodes])
    for tr, va in sp.folds:
        assert not set(pid[tr]) & set(pid[sp.test])
        assert not set(pid[va]) & set(pid[sp.test])


def test_partitions_cover_every_node_once_per_fold():
    nodes, y = _cohort()
    sp = make_splits(nodes, y)
    for tr, va in sp.folds:
        assert len(set(tr) & set(va)) == 0
        assert len(set(tr) | set(va) | set(sp.test)) == len(nodes)


def test_validation_folds_partition_the_dev_pool():
    nodes, y = _cohort()
    sp = make_splits(nodes, y)
    all_val = np.concatenate([va for _, va in sp.folds])
    assert len(all_val) == len(set(all_val)) == len(sp.dev)


def test_k_folds_and_test_fraction():
    nodes, y = _cohort(800)
    sp = make_splits(nodes, y, test_frac=0.2, n_folds=5)
    assert len(sp.folds) == 5
    assert 0.15 < len(sp.test) / len(nodes) < 0.25


def test_stratified_every_fold_has_positives():
    nodes, y = _cohort(800)
    sp = make_splits(nodes, y)
    assert y[sp.test].sum() > 0
    assert all(y[va].sum() > 0 for _, va in sp.folds)


def test_deterministic_and_seed_changes_split():
    nodes, y = _cohort()
    a, b, c = (
        make_splits(nodes, y, seed=1),
        make_splits(nodes, y, seed=1),
        make_splits(nodes, y, seed=2),
    )
    assert np.array_equal(a.test, b.test)
    assert not np.array_equal(a.test, c.test)


def test_guard_catches_a_straddling_patient():
    nodes, y = _cohort()
    sp = make_splits(nodes, y)
    bad = Splits(test=np.append(sp.test, sp.folds[0][0][0]), folds=sp.folds, seed=0)
    with pytest.raises(AssertionError):
        assert_patient_disjoint(nodes, bad)


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        make_splits([(1, datetime(2020, 1, 1))], np.array([0, 1]))


def test_describe_is_counts_only():
    nodes, y = _cohort()
    d = describe(nodes, y, make_splits(nodes, y))
    assert {"n_nodes", "n_patients", "prevalence"} <= set(d.columns)
    assert "patient_id" not in d.columns


def test_fixed_test_seed_keeps_test_set_and_changes_folds():
    nodes, y = _cohort()
    a = make_splits(nodes, y, seed=1, test_seed=0)
    b = make_splits(nodes, y, seed=2, test_seed=0)
    assert np.array_equal(a.test, b.test)
    assert not np.array_equal(a.folds[0][1], b.folds[0][1])
    assert np.array_equal(a.dev, b.dev)


def test_default_test_seed_is_unchanged_behaviour():
    nodes, y = _cohort()
    a = make_splits(nodes, y, seed=4)
    b = make_splits(nodes, y, seed=4, test_seed=4)
    assert np.array_equal(a.test, b.test)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a.folds, b.folds, strict=True))
