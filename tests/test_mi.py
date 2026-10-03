"""
Regression tests for spinnet-mi.

Runnable without pytest:  python tests/test_mi.py
(also collectable by pytest).
"""

import pathlib
import sys
import tempfile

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


def test_reduce_rho_matches_direct_contraction():
    # single-node RDMs are derived by tracing the pair RDM instead of being
    # contracted separately -- both routes must agree exactly
    G = nx.complete_graph(5)
    net = sm.flat_network(G)
    psi = sm.contract_state(net)
    for (a, b) in [(0, 1), (1, 3), (2, 4)]:
        rho_ab = sm.rho_from_state(psi, [a, b])
        for pos, v in enumerate((a, b)):
            derived = sm.reduce_rho(rho_ab, [pos], n_sites=2)
            direct = sm.rho_from_state(psi, [v])
            assert np.allclose(derived, direct, atol=1e-12), (a, b, v)
            # same via the network path (un-normalised RDM: compare normalised)
            net_rho = sm.partial_trace(net, [v])
            net_rho = net_rho / np.trace(net_rho).real
            d = derived / np.trace(derived).real
            assert np.allclose(d, net_rho, atol=1e-12), (a, b, v)
    # tracing nothing is a no-op
    rho_ab = sm.rho_from_state(psi, [0, 1])
    assert np.allclose(sm.reduce_rho(rho_ab, [0, 1], n_sites=2), rho_ab)


def test_rdm_structure_save_load_and_expectations():
    G = nx.complete_graph(5)
    net = sm.flat_network(G)
    rdms = sm.rdm_structure(net, G)

    # every node and every edge is present, unit trace, Hermitian, PSD
    assert set(rdms) == {(v,) for v in G.nodes()} | {tuple(sorted(e)) for e in G.edges()}
    for key, rho in rdms.items():
        d = 2 ** len(key)
        assert rho.shape == (d, d), key
        assert abs(np.trace(rho) - 1) < 1e-12, key
        assert np.allclose(rho, rho.conj().T, atol=1e-12), key
        assert np.linalg.eigvalsh(rho).min() > -1e-12, key

    # MI reconstructed from the stored matrices == the contracted MI structure
    mi_direct = sm.mi_from_graph(G)
    mi_stored = sm.mi_from_rdms(rdms)
    for e, val in mi_direct.items():
        assert abs(mi_stored[tuple(sorted(e))] - val) < 1e-12, e

    # a single-site expectation value agrees with the same operator (x) identity
    # evaluated in the pair RDM -- i.e. the site ordering convention holds
    sz = np.diag([1.0, -1.0])
    eye = np.eye(2)
    for (a, b) in [(0, 1), (2, 4)]:
        assert abs(sm.expect(rdms[(a, b)], np.eye(4)) - 1) < 1e-12
        assert abs(sm.expect(rdms[(a,)], sz)
                   - sm.expect(rdms[(a, b)], np.kron(sz, eye))) < 1e-12
        assert abs(sm.expect(rdms[(b,)], sz)
                   - sm.expect(rdms[(a, b)], np.kron(eye, sz))) < 1e-12

    # round-trip through disk
    with tempfile.TemporaryDirectory() as d:
        path = sm.save_rdms(pathlib.Path(d) / "k5", rdms, G=G, note="test")
        back, meta = sm.load_rdms(path)
        assert set(back) == set(rdms)
        for key in rdms:
            assert np.allclose(back[key], rdms[key], atol=0), key
        assert meta["note"] == "test" and meta["n_nodes"] == 5
        G2 = nx.from_graph6_bytes(meta["graph6"].encode())
        assert nx.is_isomorphic(G, G2) and sorted(G2.edges()) == sorted(G.edges())

    # symmetric mode: one pair per orbit (K5 is edge-transitive -> a single one)
    reps = sm.rdm_structure(net, G, symmetric=True)
    pair_keys = [k for k in reps if len(k) == 2]
    assert len(pair_keys) == 1
    mi_reps = sm.mi_from_rdms(reps)
    for key, val in mi_reps.items():
        assert abs(val - mi_stored[key]) < 1e-12, key


def test_rdm_checkpoint_resume_after_interrupt():
    G = nx.complete_graph(5)
    net = sm.flat_network(G)
    reference = sm.rdm_structure(net, G, full=True)          # 10 pairs, 5 nodes

    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "k5_full.npz"

        # simulate a kill part-way through: blow up on the 4th pair
        original = sm.rdms._unit_trace
        calls = []

        def exploding(rho):
            calls.append(1)
            if len(calls) > 3:
                raise RuntimeError("simulated interrupt")
            return original(rho)

        sm.rdms._unit_trace = exploding
        try:
            sm.rdm_structure(net, G, full=True, save_path=path,
                             checkpoint_every=1)
            raise AssertionError("the simulated interrupt did not fire")
        except RuntimeError:
            pass
        finally:
            sm.rdms._unit_trace = original

        # the file left behind is a valid, self-consistent set of RDMs
        partial, meta = sm.load_rdms(path)
        assert meta["complete"] is False
        assert 0 < meta["n_pairs"] < 10
        for key, rho in partial.items():
            assert abs(np.trace(rho) - 1) < 1e-12, key
            assert np.allclose(rho, reference[key], atol=1e-12), key
        mi_partial = sm.mi_from_rdms(partial)                # endpoints present
        assert len(mi_partial) == meta["n_pairs"]

        # resuming completes it, and only the missing pairs are contracted
        done = sm.rdm_structure(net, G, full=True, save_path=path,
                                checkpoint_every=1)
        assert set(done) == set(reference)
        for key in reference:
            assert np.allclose(done[key], reference[key], atol=1e-12), key
        back, meta = sm.load_rdms(path)
        assert meta["complete"] is True and meta["n_pairs"] == 10
        assert set(back) == set(reference)

        # a checkpoint of another graph must not be silently mixed in
        try:
            sm.rdm_structure(sm.flat_network(nx.circulant_graph(6, [1, 2])),
                             nx.circulant_graph(6, [1, 2]), save_path=path)
            raise AssertionError("expected a graph-mismatch error")
        except ValueError as exc:
            assert "different graph" in str(exc)


def test_orbit_map_expands_symmetric_rdms():
    G = nx.circulant_graph(6, [1, 2])       # octahedron: vertex- and edge-transitive
    net = sm.flat_network(G)
    reps = sm.rdm_structure(net, G, symmetric=True)

    # one pair orbit + its endpoints, with canonical (smallest) representatives
    assert set(reps) == {(0,), (1,), (0, 1)}

    # the map covers every node and every edge, and points into what is stored
    om = sm.orbit_map(G, reps)
    assert set(om) == {(v,) for v in G.nodes()} | {tuple(sorted(e)) for e in G.edges()}
    assert set(om.values()) <= set(reps)

    # representatives are exact for spectral quantities...
    full = sm.rdm_structure(net, G)
    for key, rep in om.items():
        assert np.allclose(np.linalg.eigvalsh(full[key]),
                           np.linalg.eigvalsh(reps[rep]), atol=1e-12), key

    # ...but are NOT the same matrix (they differ by a local unitary)
    assert np.abs(full[(3,)] - reps[(0,)]).max() > 1e-3

    # so the MI of every edge can be recovered from 3 stored matrices
    mi_expanded = sm.mi_from_rdms(reps, G=G)
    mi_direct = canon(sm.mi_from_graph(G))
    assert set(mi_expanded) == set(mi_direct)
    for key, val in mi_direct.items():
        assert abs(mi_expanded[key] - val) < 1e-12, key

    # same over all node pairs
    reps_full = sm.rdm_structure(net, G, full=True, symmetric=True)
    mi_full = sm.mi_from_rdms(reps_full, G=G, full=True)
    mi_ref = canon(sm.mi_from_graph(G, full=True))
    assert set(mi_full) == set(mi_ref)
    for key, val in mi_ref.items():
        assert abs(mi_full[key] - val) < 1e-12, key


def test_circuit_orderings_and_cost_model():
    # ordering/cost functions need no PennyLane
    G = nx.circulant_graph(8, [1, 3])                 # W(4,2), n=8
    n = G.number_of_nodes()

    order = sm.min_width_order(G, seed=0)
    assert sorted(order) == sorted(G.nodes())
    m = sm.metrics(G, order)

    # identities the cost model claims, on several orderings
    for o in (order, sm.min_depth_order(G), sm.pareto_order(G, 0.3, iterations=2000),
              list(G.nodes())):
        mm = sm.metrics(G, o)
        d = sm.indegrees(G, o)
        assert sum(d.values()) == G.number_of_edges() == 2 * n
        assert mm["qubits"] == 2 * n + sum(1 for v in G if d[v] <= 1)
        assert mm["projections"] == mm["qubits"] - n
        assert mm["two_qubit_gates"] == 9 * n
        assert mm["qubits"] >= 2 * n + 2            # the floor, not 2n+1

    # min_width_order must be no worse than an arbitrary order
    assert m["qubits"] <= sm.metrics(G, list(G.nodes()))["qubits"]


def test_circuit_reproduces_tensor_network_state():
    try:
        import pennylane  # noqa: F401
    except ImportError:
        print("  (pennylane not installed -- circuit test skipped)")
        return

    for G in (nx.complete_graph(5), nx.circulant_graph(6, [1, 2])):
        N = G.number_of_nodes()
        ks = [f"k{i}" for i in range(N)]
        spec = sm.build_circuit(G)

        # the compiler reports its own leg pairing; the network built from it
        # must be the very same state
        net = sm.get_network([sm.singlet()] * G.number_of_edges(),
                             spec["pairs"], sm.get_iota(), N=N)
        ref = np.asarray(sm.contract_state(net).transpose(*ks).data).ravel()
        ref = ref / np.linalg.norm(ref)

        psi = sm.circuit_state(G).ravel()             # already in node order
        assert abs(abs(np.vdot(psi, ref)) - 1) < 1e-10

        # cost model vs the actual compiled circuit
        m = sm.metrics(G, spec["order"])
        assert spec["n_wires"] == m["qubits"]
        assert len(spec["proj"]) == m["projections"]
        assert len(spec["res"]) == N
        assert sorted(spec["res"] + spec["proj"]) == list(range(spec["n_wires"]))
        assert sm.circuit_depth(G, spec["order"]) <= m["depth_model"]

        # flat_network uses a different slot assignment, so the states differ by
        # local unitaries -- MI, the physical invariant, must agree exactly
        mi_circ = _mi_from_vector(psi.reshape([2] * N), N,
                                  [tuple(sorted(e)) for e in G.edges()])
        mi_net = sm.mi_from_graph(G)
        for key, val in mi_net.items():
            assert abs(mi_circ[tuple(sorted(key))] - val) < 1e-12, key


def _mi_from_vector(psi, N, pairs):
    """Edge MI straight from a state vector, independent of the package."""
    def ent(keep):
        ax = [i for i in range(N) if i not in keep]
        t = np.tensordot(psi, psi.conj(), axes=(ax, ax))
        d = 2 ** len(keep)
        w = np.linalg.eigvalsh(t.reshape(d, d))
        w = w[w > 1e-12]
        return float(-(w * np.log2(w)).sum())
    site = {}
    out = {}
    for a, b in pairs:
        for v in (a, b):
            site.setdefault(v, ent([v]))
        out[(a, b)] = site[a] + site[b] - ent([a, b])
    return out


def test_circuit_holonomy_matches_network():
    try:
        import pennylane  # noqa: F401
    except ImportError:
        print("  (pennylane not installed -- holonomy test skipped)")
        return

    rng = np.random.default_rng(7)

    def su2():
        a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
        nrm = np.sqrt(abs(a) ** 2 + abs(b) ** 2)
        a, b = a / nrm, b / nrm
        return np.array([[a, -np.conj(b)], [b, np.conj(a)]])

    G = nx.complete_graph(5)
    N = G.number_of_nodes()
    ks = [f"k{i}" for i in range(N)]
    sing = sm.singlet().reshape(2, 2)

    spec0 = sm.build_circuit(G)
    hol = {e: su2() for e in spec0["directed"][:3]}
    spec = sm.build_circuit(G, holonomies=hol)
    v, p = sm.projected_state(spec)
    psi = np.transpose(v.reshape([2] * N), np.argsort(spec["order"])).ravel()

    # documented convention: h acts on the leg at the TARGET node of u->v,
    # i.e. L'[i, j] = sum_k h[j, k] L[i, k]  ==  sing @ h.T
    links = [sing @ hol[e].T if e in hol else sing for e in spec["directed"]]
    net = sm.get_network(links, spec["pairs"], sm.get_iota(), N=N)
    ref = np.asarray(sm.contract_state(net).transpose(*ks).data).ravel()
    ref = ref / np.linalg.norm(ref)
    assert abs(abs(np.vdot(psi, ref)) - 1) < 1e-10

    # a non-trivial holonomy must actually change something
    flat, p_flat = sm.projected_state(spec0)
    assert abs(p - p_flat) > 1e-6
    assert abs(np.vdot(psi, sm.circuit_state(G).ravel())) < 1 - 1e-6

    # identity holonomies are a no-op
    ident = sm.circuit_state(G, holonomies={e: np.eye(2) for e in spec0["directed"]})
    assert abs(abs(np.vdot(ident.ravel(), sm.circuit_state(G).ravel())) - 1) < 1e-12


def test_get_state_tensor_axis_order_at_n_ge_10():
    """Axes of the dense state must follow NODE order, not string order.

    `sorted(net.outer_inds())` is lexicographic, so from N = 11 on it puts
    'k10' between 'k1' and 'k2' and silently permutes the state's axes.
    """
    from spinnet_mi.network import contract_state, index_sort_key

    assert sorted(["k0", "k10", "k2", "m3_4", "m12_4"], key=index_sort_key) == \
        ["k0", "k2", "k10", "m3_4", "m12_4"]

    for n in (5, 12):
        G = nx.random_regular_graph(4, n, seed=1)
        net = sm.flat_network(G)
        v = sm.get_state_tensor(net)
        ref = contract_state(net).to_dense([f"k{i}" for i in range(n)]).ravel()
        assert abs(abs(np.vdot(v, ref)) - 1) < 1e-10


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


def _mixed_spin_k5():
    '''K5 as two edge-disjoint Hamiltonian cycles: spin 1/2 on one, spin 1 on
    the other, so every node has two legs of each spin.'''
    from sympy import Rational
    half = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    one = [(0, 2), (2, 4), (4, 1), (1, 3), (3, 0)]
    return half + one, [Rational(1, 2)] * 5 + [1] * 5


def _node_entropies(psi):
    '''Single-node and pair entropies of a dense state (axis i = node i).'''
    N = psi.ndim
    out = {}
    for keep in [(v,) for v in range(N)] + [(a, b) for a in range(N)
                                            for b in range(a + 1, N)]:
        rest = [i for i in range(N) if i not in keep]
        m = np.transpose(psi, list(keep) + rest).reshape(
            int(np.prod([psi.shape[i] for i in keep])), -1)
        p = np.linalg.svd(m, compute_uv=False) ** 2
        p = p[p > 1e-14] / p.sum()
        out[keep] = float(-(p * np.log2(p)).sum())
    return out


def test_engine_spins_and_holonomies_follow_input_order():
    # Regression: SpinNetwork attached spins[i]/holonomies[i] to the i-th edge
    # of nx.Graph(connectivity).edges() instead of the i-th input edge, and
    # built each node's 4j symbol with spins in neighbour order instead of the
    # edges_to_pairs slot order. With mixed spins either error is visible.
    try:
        import sympy  # noqa: F401
    except ImportError:
        print("  (sympy not installed -- engine test skipped)")
        return
    import random

    from sympy import Rational, cos, sin

    from spinnet_mi.engine import Holonomy, SpinNetwork
    edges, spins = _mixed_spin_k5()
    # a non-trivial holonomy on one spin-1/2 link, identity elsewhere
    t = Rational(1, 3)
    hol = {e: Holonomy(s, 1, 0) for e, s in zip(edges, spins)}
    hol[(1, 2)] = Holonomy(Rational(1, 2), cos(t), sin(t))

    reference = None
    rng = random.Random(0)
    for trial in range(3):
        order = list(range(len(edges)))
        if trial:
            rng.shuffle(order)
        conn = [edges[i] for i in order]
        sn = SpinNetwork(conn, [spins[i] for i in order], [hol[e] for e in conn])
        # every input edge carries the spin and holonomy it was given
        for e, i in zip(conn, order):
            assert sn.G[e[0]][e[1]]['spin'] == spins[i]
            assert sn.G[e[0]][e[1]]['h'] is hol[e]
        psi = np.asarray(sn.state_vector(), dtype=complex)
        assert psi.size == 2 ** 5         # two-dimensional intertwiners
        psi = psi.reshape((2,) * 5)       # state_vector is flat, node order
        ent = _node_entropies(psi)
        if reference is None:
            reference = ent
        # reordering the input only relabels slots: local unitaries per node
        for k in reference:
            assert abs(ent[k] - reference[k]) < 1e-10, (trial, k)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} tests passed.")
