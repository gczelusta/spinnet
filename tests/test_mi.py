"""
Regression tests for spinnet-mi.

Runnable without pytest:  python tests/test_mi.py
(also collectable by pytest).
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import networkx as nx
import numpy as np

import spinnet_mi as sm

K5_EDGE_MI = 0.122613  # known uniform edge MI of K5 (bits), see the paper


def canon(mis: dict) -> dict:
    """Re-key an MI dict by canonical (min, max) pairs for comparison."""
    return {tuple(sorted(k)): v for k, v in mis.items()}


def test_iota_orthonormal():
    iota = sm.get_iota()
    assert iota.shape == (2, 2, 2, 2, 2)
    gram = np.einsum('kabcd,labcd->kl', iota.conj(), iota)
    assert np.allclose(gram, np.eye(2), atol=1e-12)


def test_singlet():
    eps = sm.singlet()
    assert np.allclose(eps, -eps.T)                      # antisymmetric
    assert np.isclose((np.abs(eps) ** 2).sum(), 1.0)     # normalised


def test_edges_to_pairs_roundtrip():
    G = nx.complete_graph(5)
    edges = list(G.edges())
    pairs = sm.edges_to_pairs(edges)
    assert sm.pairs_to_edges(pairs) == edges
    # every leg 0..4N-1 used exactly once on a closed 4-regular graph
    legs = [leg for p in pairs for leg in p]
    assert sorted(legs) == list(range(4 * 5))


def test_k5_uniform_and_pipelines_agree():
    G = nx.complete_graph(5)
    mi_plain = canon(sm.mi_from_graph(G))
    mi_sym = canon(sm.mi_from_graph_symmetric(G))
    assert set(mi_plain) == set(mi_sym) and len(mi_plain) == 10
    # plain vs orbit-reduced: machine precision
    diff = max(abs(mi_plain[k] - mi_sym[k]) for k in mi_plain)
    assert diff < 1e-12, diff
    # uniform edge MI at the known value
    vals = np.array(list(mi_plain.values()))
    assert vals.std() < 1e-12
    assert abs(vals.mean() - K5_EDGE_MI) < 1e-6


def test_full_mi_pipelines_agree_on_w62():
    # W(6,2) = Ci_12(1,5): vertex- and edge-transitive, has non-adjacent pairs.
    G = nx.circulant_graph(12, [1, 5])
    assert sm.is_vertex_transitive(G) and sm.is_edge_transitive(G)
    mi_plain = canon(sm.mi_from_graph(G, full=True))
    mi_sym = canon(sm.mi_from_graph_symmetric(G, full=True))
    assert set(mi_plain) == set(mi_sym) and len(mi_plain) == 12 * 11 // 2
    diff = max(abs(mi_plain[k] - mi_sym[k]) for k in mi_plain)
    assert diff < 1e-12, diff
    # edge MI uniform (edge-transitive); twin pairs (i, i+6) carry the peak
    edge_vals = np.array([mi_plain[tuple(sorted(e))] for e in G.edges()])
    assert edge_vals.std() < 1e-12
    twin = mi_plain[(0, 6)]
    assert twin > edge_vals.mean()


def test_network_path_matches_dense_path():
    # entropy()/mutual_info() contract per-RDM from the network ('greedy'),
    # mi_from_graph uses the dense-once path at this N -- compare the two.
    G = nx.complete_graph(5)
    net = sm.flat_network(G)
    mi_net = sm.mutual_info(net, [0], [1])
    mi_dense = canon(sm.mi_from_graph(G))[(0, 1)]
    assert abs(mi_net - mi_dense) < 1e-12
    # forcing the network path inside the structure scan gives the same too
    mi_forced = canon(sm.mutual_information_structure(net, G, dense_max_n=0))
    diff = max(abs(mi_forced[k] - canon(sm.mi_from_graph(G))[k]) for k in mi_forced)
    assert diff < 1e-12, diff


def test_engine_optional():
    # engine (sympy) is optional; if importable, its iota must be orthonormal
    try:
        import sympy  # noqa: F401
    except ImportError:
        print("  (sympy not installed -- engine test skipped)")
        return
    from sympy import Rational

    from spinnet_mi.engine import Wigner4j
    iota = Wigner4j(*([Rational(1, 2)] * 4)).tensor_numeric()
    assert iota.shape == (2, 2, 2, 2, 2)
    gram = np.einsum('kabcd,labcd->kl', np.conj(iota), iota)
    assert np.allclose(gram, np.eye(2), atol=1e-12)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} tests passed.")
