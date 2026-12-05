import numpy as np

from ehrgraph.eval import cloud_analysis as C


def test_fast_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.normal(size=300) + y
    assert abs(C.fast_auc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_decision_rule():
    assert C.decide(0.03, 0.01, 0.05) == "helps"
    assert C.decide(0.001, -0.004, 0.006).startswith("no benefit")
    assert C.decide(0.02, -0.01, 0.05) == "inconclusive"
    assert C.decide(-0.03, -0.05, -0.01) == "worse"


def test_patient_resample_keeps_patients_whole():
    groups = np.repeat(np.arange(50), 3)
    idx = C.patient_resample(groups, np.random.default_rng(1))
    counts = np.bincount(groups[idx], minlength=50)
    assert set(counts) <= {0, 3, 6, 9, 12, 15}


def test_two_level_detects_a_real_difference_and_a_null():
    rng = np.random.default_rng(2)
    n = 600
    y = rng.integers(0, 2, n)
    groups = np.repeat(np.arange(n // 2), 2)
    better = lambda k, s: rng.normal(size=n) * 0.5 + y * 1.5  # noqa: E731
    worse = lambda k, s: rng.normal(size=n) * 0.5 + y * 0.5  # noqa: E731
    seeds = list(range(8))
    real = C.two_level_diff(better, worse, y, groups, seeds, [5], n_boot=200)
    assert real["lo"] > 0 and real["decision"] == "helps"
    base = rng.normal(size=n) + y
    null = C.two_level_diff(lambda k, s: base, lambda k, s: base, y, groups, seeds, [5], n_boot=200)
    assert null["decision"].startswith("no benefit") and abs(null["mean"]) < 1e-12
