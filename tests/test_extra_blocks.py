import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("gensim")  # the gnn extra; CI installs only the dev extra

from ehrgraph.gnn.extra_blocks import ontology_expand, sgc_block, spectral_block


def _two_clusters(n=20):
    """Two dense clusters joined by one edge, plus two isolated nodes."""
    g = nx.Graph()
    nodes = [(i, 0) for i in range(2 * n + 2)]
    g.add_nodes_from(nodes)
    for lo in (0, n):
        for i in range(lo, lo + n):
            for j in range(i + 1, lo + n):
                g.add_edge(nodes[i], nodes[j])
    g.add_edge(nodes[0], nodes[n])
    return g, nodes


def test_spectral_separates_two_clusters_and_flags_isolates():
    g, nodes = _two_clusters()
    b = spectral_block(g, nodes, dim=4)
    n = 20
    first = b.values[:, 0]
    # the first non-trivial eigenvector (Fiedler) has opposite signs on the two clusters
    assert np.sign(first[1:n].mean()) != np.sign(first[n + 1 : 2 * n].mean())
    # the two isolated stays are outside the largest component, zeros + flag
    assert b.values[-2:, -1].tolist() == [1.0, 1.0]
    assert not b.values[-2:, :-1].any()
    assert b.values[:-2, -1].sum() == 0
    assert b.meta["outside_lcc"] == 2


def test_spectral_is_deterministic():
    g, nodes = _two_clusters()
    a, b = spectral_block(g, nodes, dim=3, seed=1), spectral_block(g, nodes, dim=3, seed=1)
    assert np.allclose(np.abs(a.values), np.abs(b.values), atol=1e-5)


def test_sgc_smooths_toward_neighbours_and_keeps_isolates():
    g, nodes = _two_clusters(5)
    x = np.zeros((len(nodes), 1))
    x[0] = 10.0
    x[-1] = 7.0  # an isolated node
    z = sgc_block(g, nodes, x, hops=2).values
    assert z[1, 0] > 0 and z[1, 0] < 10  # a neighbour picks up some of node 0's value
    assert z[0, 0] < 10  # and node 0 gives some away
    assert abs(z[-1, 0] - 7.0) < 1e-5  # an isolate is unchanged


def test_sgc_zero_hops_is_identity():
    g, nodes = _two_clusters(5)
    x = np.random.default_rng(0).normal(size=(len(nodes), 3))
    assert np.allclose(sgc_block(g, nodes, x, hops=0).values, x, atol=1e-5)


def test_ontology_expansion_shares_columns_between_siblings():
    # leaf codes 1 and 2 share parent 100; leaf 3 has parent 200
    codes = ["OMOP/1", "OMOP/2", "OMOP/3"]
    m = sp.csr_matrix(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float))
    anc = {1: {100}, 2: {100}, 3: {200}}
    out, new_codes = ontology_expand(m, codes, anc, max_share=1.0)
    out = out.toarray()
    c100 = new_codes.index("OMOP/100")
    assert out[0, c100] == 1 and out[1, c100] == 1 and out[2, c100] == 0
    assert out[:, :3].tolist() == np.eye(3).tolist()  # originals kept


def test_ontology_expansion_routes_through_ancestors_already_present():
    codes = ["OMOP/1", "OMOP/100"]  # 100 is both a column and 1's ancestor
    m = sp.csr_matrix(np.array([[1, 0], [0, 1]], dtype=float))
    out, _ = ontology_expand(m, codes, {1: {100}}, max_share=1.0)
    assert out.toarray().tolist() == [[1.0, 1.0], [0.0, 1.0]]


def test_ontology_expansion_drops_overly_common_ancestors():
    codes = [f"OMOP/{i}" for i in range(1, 5)]
    m = sp.csr_matrix(np.eye(4))
    anc = {i: {999} for i in range(1, 5)}  # 999 would be on for everyone
    out, new_codes = ontology_expand(m, codes, anc, max_share=0.5)
    assert "OMOP/999" not in new_codes
    assert out.shape[1] == 4


def test_ontology_expansion_ignores_non_omop_codes():
    out, new_codes = ontology_expand(sp.csr_matrix(np.eye(2)), ["ICD9CM/1", "ICD9CM/2"], {})
    assert new_codes == ["ICD9CM/1", "ICD9CM/2"]
    assert out.toarray().tolist() == np.eye(2).tolist()
