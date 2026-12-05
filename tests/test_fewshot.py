import numpy as np

from ehrgraph.gnn.fewshot import sample_k_shot


def _y():
    return np.array([1] * 30 + [0] * 70)


def test_draws_k_per_class_from_the_pool_only():
    y = _y()
    pool = np.arange(10, 90)
    sub = sample_k_shot(y, pool, k=5, seed=1)
    assert len(sub) == 10 and y[sub].sum() == 5
    assert set(sub) <= set(pool)


def test_same_seed_same_draw_and_different_seed_differs():
    y, pool = _y(), np.arange(100)
    a, b, c = (sample_k_shot(y, pool, 5, s) for s in (1, 1, 2))
    assert (a == b).all() and not (a == c).all()


def test_small_class_is_taken_whole():
    y = np.array([1, 1, 0, 0, 0, 0])
    sub = sample_k_shot(y, np.arange(6), k=5, seed=0)
    assert y[sub].sum() == 2 and (y[sub] == 0).sum() == 4
