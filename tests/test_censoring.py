from datetime import datetime

import networkx as nx

from ehrgraph.data.loader import events_all, events_before
from ehrgraph.graphs.null_model import build_null_graph
from ehrgraph.graphs.similarity import (
    cosine_similarity_matrix,
    mutual_knn,
    to_networkx,
    to_tfidf,
    top_k_sparsify,
)
from ehrgraph.graphs.vectorize import build_node_vectors
from tests.fixtures.make_synthetic import (
    FakeDatabase,
    cohort_for_vectorization,
    subject_with_events_around,
)


def test_events_before_excludes_boundary_and_future():
    prediction_time = datetime(2020, 12, 1)
    subject = subject_with_events_around(prediction_time)

    result = events_before(subject, prediction_time)

    codes = {e.code for e in result}
    assert codes == {"before/1", "before/2"}
    assert all(e.time < prediction_time for e in result)


def test_events_before_is_not_a_no_op():
    """The failure mode that matters most: censoring silently doing nothing
    would still produce a graph, just a wrong one, with no error anywhere."""
    prediction_time = datetime(2020, 12, 1)
    subject = subject_with_events_around(prediction_time)

    safe = events_before(subject, prediction_time)
    leaky = events_all(subject)

    assert len(safe) < len(leaky)
    assert {e.code for e in safe} != {e.code for e in leaky}


def test_events_before_property_no_future_event_ever_included():
    """Property-style check across several prediction times on the same subject."""
    subject = subject_with_events_around(datetime(2020, 12, 1))
    for cutoff in [datetime(2019, 1, 1), datetime(2020, 6, 1), datetime(2021, 6, 1)]:
        result = events_before(subject, cutoff)
        assert all(e.time < cutoff for e in result)


def _build_graph(nodes, db, censor: bool, seed: int) -> nx.Graph:
    """The real safe/leaky graph-construction pipeline (issues #4-#8), run
    end to end on a synthetic cohort -- used here purely to check
    determinism, not correctness (that's covered elsewhere per-stage)."""
    matrix, node_order, _ = build_node_vectors(
        db, nodes, table="condition", censor=censor, weighting="binary", dedup="per_patient"
    )
    sim = cosine_similarity_matrix(to_tfidf(matrix))
    graph = to_networkx(mutual_knn(top_k_sparsify(sim, k=2)), node_order)
    return build_null_graph(graph, seed=seed)


def test_determinism_same_seed_gives_identical_graph_hash():
    """The last of issue #9's four tests, closed out now that issues #6-#8
    (the real safe/leaky/null graph pipeline) exist to hash. Same inputs
    and same seed must produce byte-for-byte the same graph -- if this
    ever flakes, something in the pipeline picked up hidden randomness
    (unordered set/dict iteration, an unseeded RNG call, etc.), and every
    result downstream would be unreproducible."""
    db = cohort_for_vectorization()
    today = datetime(2024, 1, 1)
    nodes = [(10, today), (11, today), (12, today)]

    graph_a = _build_graph(nodes, db, censor=True, seed=7)
    graph_b = _build_graph(nodes, db, censor=True, seed=7)

    hash_a = nx.weisfeiler_lehman_graph_hash(graph_a, edge_attr="weight")
    hash_b = nx.weisfeiler_lehman_graph_hash(graph_b, edge_attr="weight")
    assert hash_a == hash_b


def test_events_within_window_zero_equals_safe():
    from ehrgraph.data.loader import events_within_window

    prediction_time = datetime(2020, 12, 1)
    subject = subject_with_events_around(prediction_time)

    assert events_within_window(subject, prediction_time, 0) == events_before(
        subject, prediction_time
    )


def test_events_within_window_grows_with_dose():
    from ehrgraph.data.loader import events_within_window

    prediction_time = datetime(2020, 12, 1)
    subject = subject_with_events_around(prediction_time)

    def codes(days):
        return {e.code for e in events_within_window(subject, prediction_time, days)}

    assert codes(0) == {"before/1", "before/2"}
    assert codes(1) == {"before/1", "before/2", "at_boundary"}
    # after/1 is exactly 31 days out: strict boundary, so in only from 32.
    assert "after/1" not in codes(31)
    assert "after/1" in codes(32)
    assert codes(32) <= {e.code for e in events_all(subject)}


def test_events_within_window_rejects_negative():
    import pytest

    from ehrgraph.data.loader import events_within_window

    pt = datetime(2020, 12, 1)
    with pytest.raises(ValueError):
        events_within_window(subject_with_events_around(pt), pt, -1)


def test_build_node_vectors_leak_days_is_graded():
    from ehrgraph.data.loader import Event
    from tests.fixtures.make_synthetic import FakeSubject

    pt = datetime(2020, 12, 1)
    subject = FakeSubject(
        1,
        [
            Event(time=datetime(2020, 1, 1), code="a", table="condition"),
            Event(time=datetime(2020, 12, 11), code="b", table="condition"),  # +10 days
            Event(time=datetime(2022, 1, 1), code="c", table="condition"),  # +1 year
        ],
    )
    db = FakeDatabase({1: subject})
    nodes = [(1, pt)]

    def nnz(**kw):
        return build_node_vectors(db, nodes, table="condition", **kw)[0].nnz

    assert nnz(censor=True) == 1
    assert nnz(censor=True, leak_days=0) == 1
    assert nnz(censor=True, leak_days=30) == 2
    assert nnz(censor=True, leak_days=800) == 3
    assert nnz(censor=False) == 3


def test_leak_days_requires_censor():
    import pytest

    db = FakeDatabase({1: subject_with_events_around(datetime(2020, 12, 1))})
    with pytest.raises(ValueError):
        build_node_vectors(db, [(1, datetime(2020, 12, 1))], table="", censor=False, leak_days=5)
