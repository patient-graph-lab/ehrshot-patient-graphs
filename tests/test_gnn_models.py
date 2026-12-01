import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ehrgraph.gnn.models import ARCHITECTURES, build_model  # noqa: E402
from ehrgraph.gnn.train import fit_predict, metrics, run_cell  # noqa: E402


def _toy(n=300, seed=0):
    """Two communities; the label is the community; features are weak noise."""
    rng = np.random.default_rng(seed)
    y = (np.arange(n) >= n // 2).astype(int)
    x = rng.normal(size=(n, 4)) + 0.15 * y[:, None]
    src, dst = [], []
    for _ in range(n * 6):
        a = rng.integers(n)
        same = rng.random() < 0.9
        pool = np.flatnonzero(y == y[a]) if same else np.flatnonzero(y != y[a])
        b = rng.choice(pool)
        if a != b:
            src += [a, b]
            dst += [b, a]
    return x, y, np.array([src, dst])


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_every_model_runs_and_scores_all_nodes(name):
    x, y, ei = _toy()
    s = fit_predict(name, x, y, ei, np.arange(0, 300, 2), seed=0)
    assert s.shape == (300,) and np.isfinite(s).all()


def test_graph_models_beat_feature_only_when_edges_are_informative():
    x, y, ei = _toy()
    rng = np.random.default_rng(1)
    idx = rng.permutation(300)
    folds = [(idx[:200], idx[200:])]
    lr = run_cell("lr", x, y, ei, folds)[0]["auroc"]
    gcn = run_cell("gcn", x, y, ei, folds)[0]["auroc"]
    assert gcn > lr + 0.1


def test_training_does_not_read_validation_labels():
    x, y, ei = _toy()
    tr = np.arange(0, 300, 2)
    a = fit_predict("gcn", x, y, ei, tr, seed=3)
    y2 = y.copy()
    y2[1::2] = 1 - y2[1::2]  # flip every non-training label
    b = fit_predict("gcn", x, y2, ei, tr, seed=3)
    assert np.allclose(a, b)


def test_deterministic_for_a_seed():
    x, y, ei = _toy()
    tr = np.arange(0, 300, 2)
    assert np.allclose(
        fit_predict("sage", x, y, ei, tr, seed=5), fit_predict("sage", x, y, ei, tr, seed=5)
    )


def test_metrics_perfect_and_unknown_model():
    y = np.array([0, 0, 1, 1])
    m = metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["auroc"] == 1.0 and m["auprc"] == 1.0 and m["f1"] == 1.0
    with pytest.raises(ValueError):
        build_model("transformer", 3)
