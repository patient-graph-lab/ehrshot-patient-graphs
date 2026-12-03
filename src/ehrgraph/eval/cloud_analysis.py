"""Analysis of the cloud run's per-stay test scores, as fixed in docs/project2-analysis-plan.md.

The cloud jobs return one score per test stay for every (task, model, label budget, seed, network,
input). From those we compute a paired difference of two cells in test AUROC and its
uncertainty with a TWO-LEVEL bootstrap: resample the seeds (which labelled stays were drawn, and
the initialisation) and, independently, the test patients (all of a patient's test stays
together). Resampling patients alone would be too narrow, because the variance from which few
stays get labelled is large.

Decision rule (fixed in advance):
  helps                     95% interval excludes 0 and the mean is at least +margin
  no benefit >= margin      the whole 95% interval lies inside +-margin (an equivalence claim)
  worse                     95% interval below 0 and the mean at most -margin
  inconclusive              anything else
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

MARGIN = 0.01


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve from ranks (ties get average ranks)."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_scores(path: Path) -> dict[tuple, np.ndarray]:
    """{(task, model, k, seed, net, input_or_protocol): float32 scores of the test stays}."""
    z = np.load(path)
    out = {}
    for key in z.files:
        task, model, k, seed, net, third = key.split("__")
        out[(task, model, int(k), int(seed), net, third)] = z[key].astype(np.float32)
    return out


def decide(mean: float, lo: float, hi: float, margin: float = MARGIN) -> str:
    if lo > 0 and mean >= margin:
        return "helps"
    if -margin <= lo and hi <= margin:
        return f"no benefit of {margin} or more (equivalence)"
    if hi < 0 and mean <= -margin:
        return "worse"
    return "inconclusive"


def patient_resample(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of a patient-level bootstrap sample of the test stays."""
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    pick = rng.integers(0, len(uniq), len(uniq))
    return np.concatenate([members[i] for i in pick])


def two_level_diff(
    cell_a: Callable[[int, int], np.ndarray],
    cell_b: Callable[[int, int], np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    seeds: list[int],
    budgets: list[int],
    n_boot: int = 1000,
    rng_seed: int = 0,
) -> dict:
    """Mean over seeds and budgets of AUROC(a) - AUROC(b), with a two-level bootstrap interval.

    `cell_a(k, seed)` and `cell_b(k, seed)` return the test scores of the two cells."""
    rng = np.random.default_rng(rng_seed)

    def point(idx: np.ndarray, use: list[int]) -> float:
        vals = []
        for s in use:
            for k in budgets:
                vals.append(
                    fast_auc(y[idx], cell_a(k, s)[idx]) - fast_auc(y[idx], cell_b(k, s)[idx])
                )
        return float(np.nanmean(vals))

    full = np.arange(len(y))
    per_seed = np.array(
        [
            np.nanmean([fast_auc(y, cell_a(k, s)) - fast_auc(y, cell_b(k, s)) for k in budgets])
            for s in seeds
        ]
    )
    boots = np.empty(n_boot)
    for b in range(n_boot):
        use = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]
        boots[b] = point(patient_resample(groups, rng), use)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mean = float(per_seed.mean())
    return {
        "mean": mean,
        "lo": float(lo),
        "hi": float(hi),
        "n_seeds": len(seeds),
        "share_seeds_a_wins": float((per_seed > 0).mean()),
        "decision": decide(mean, lo, hi),
        "point_check": point(full, seeds),
    }
