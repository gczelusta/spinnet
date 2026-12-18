"""
Regression tests for spinnet.

Runnable without pytest:  python tests/test_mi.py
(also collectable by pytest).
"""

import itertools
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import networkx as nx
import numpy as np

import spinnet as sn

K5_EDGE_MI = 0.122613  # known uniform edge MI of K5 (bits), see the paper


def canon(mis: dict) -> dict:
    """Re-key an MI dict by canonical (min, max) pairs for comparison."""
    return {tuple(sorted(k)): v for k, v in mis.items()}


def test_iota_orthonormal():
    iota = sn.get_iota()
    assert iota.shape == (2, 2, 2, 2, 2)
    gram = np.einsum('kabcd,labcd->kl', iota.conj(), iota)
    assert np.allclose(gram, np.eye(2), atol=1e-12)


def test_singlet():
    eps = sn.singlet()
    assert np.allclose(eps, -eps.T)                      # antisymmetric
    assert np.isclose((np.abs(eps) ** 2).sum(), 1.0)     # normalised


def test_edges_to_pairs_roundtrip():
    G = nx.complete_graph(5)
    edges = list(G.edges())
    pairs = sn.edges_to_pairs(edges)
    assert sn.pairs_to_edges(pairs) == edges
    # every leg 0..4N-1 used exactly once on a closed 4-regular graph
    legs = [leg for p in pairs for leg in p]
    assert sorted(legs) == list(range(4 * 5))


def test_k5_uniform_and_pipelines_agree():
    G = nx.complete_graph(5)
    mi_plain = canon(sn.mi_from_graph(G))
    mi_sym = canon(sn.mi_from_graph_symmetric(G))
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
    assert sn.is_vertex_transitive(G) and sn.is_edge_transitive(G)
    mi_plain = canon(sn.mi_from_graph(G, full=True))
    mi_sym = canon(sn.mi_from_graph_symmetric(G, full=True))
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
    net = sn.flat_network(G)
    mi_net = sn.mutual_info(net, [0], [1])
    mi_dense = canon(sn.mi_from_graph(G))[(0, 1)]
    assert abs(mi_net - mi_dense) < 1e-12
    # forcing the network path inside the structure scan gives the same too
    mi_forced = canon(sn.mutual_information_structure(net, G, dense_max_n=0))
    diff = max(abs(mi_forced[k] - canon(sn.mi_from_graph(G))[k]) for k in mi_forced)
    assert diff < 1e-12, diff


def test_reduce_rho_matches_direct_contraction():
    # single-node RDMs are derived by tracing the pair RDM instead of being
    # contracted separately -- both routes must agree exactly
    G = nx.complete_graph(5)
    net = sn.flat_network(G)
    psi = sn.contract_state(net)
    for (a, b) in [(0, 1), (1, 3), (2, 4)]:
        rho_ab = sn.rho_from_state(psi, [a, b])
        for pos, v in enumerate((a, b)):
            derived = sn.reduce_rho(rho_ab, [pos], n_sites=2)
            direct = sn.rho_from_state(psi, [v])
            assert np.allclose(derived, direct, atol=1e-12), (a, b, v)
            # same via the network path (un-normalised RDM: compare normalised)
            net_rho = sn.partial_trace(net, [v])
            net_rho = net_rho / np.trace(net_rho).real
            d = derived / np.trace(derived).real
            assert np.allclose(d, net_rho, atol=1e-12), (a, b, v)
    # tracing nothing is a no-op
    rho_ab = sn.rho_from_state(psi, [0, 1])
    assert np.allclose(sn.reduce_rho(rho_ab, [0, 1], n_sites=2), rho_ab)


def test_rdm_structure_save_load_and_expectations():
    G = nx.complete_graph(5)
    net = sn.flat_network(G)
    rdms = sn.rdm_structure(net, G)

    # every node and every edge is present, unit trace, Hermitian, PSD
    assert set(rdms) == {(v,) for v in G.nodes()} | {tuple(sorted(e)) for e in G.edges()}
    for key, rho in rdms.items():
        d = 2 ** len(key)
        assert rho.shape == (d, d), key
        assert abs(np.trace(rho) - 1) < 1e-12, key
        assert np.allclose(rho, rho.conj().T, atol=1e-12), key
        assert np.linalg.eigvalsh(rho).min() > -1e-12, key

    # MI reconstructed from the stored matrices == the contracted MI structure
    mi_direct = sn.mi_from_graph(G)
    mi_stored = sn.mi_from_rdms(rdms)
    for e, val in mi_direct.items():
        assert abs(mi_stored[tuple(sorted(e))] - val) < 1e-12, e

    # a single-site expectation value agrees with the same operator (x) identity
    # evaluated in the pair RDM -- i.e. the site ordering convention holds
    sz = np.diag([1.0, -1.0])
    eye = np.eye(2)
    for (a, b) in [(0, 1), (2, 4)]:
        assert abs(sn.expect(rdms[(a, b)], np.eye(4)) - 1) < 1e-12
        assert abs(sn.expect(rdms[(a,)], sz)
                   - sn.expect(rdms[(a, b)], np.kron(sz, eye))) < 1e-12
        assert abs(sn.expect(rdms[(b,)], sz)
                   - sn.expect(rdms[(a, b)], np.kron(eye, sz))) < 1e-12

    # round-trip through disk
    with tempfile.TemporaryDirectory() as d:
        path = sn.save_rdms(pathlib.Path(d) / "k5", rdms, G=G, note="test")
        back, meta = sn.load_rdms(path)
        assert set(back) == set(rdms)
        for key in rdms:
            assert np.allclose(back[key], rdms[key], atol=0), key
        assert meta["note"] == "test" and meta["n_nodes"] == 5
        G2 = nx.from_graph6_bytes(meta["graph6"].encode())
        assert nx.is_isomorphic(G, G2) and sorted(G2.edges()) == sorted(G.edges())

    # symmetric mode: one pair per orbit (K5 is edge-transitive -> a single one)
    reps = sn.rdm_structure(net, G, symmetric=True)
    pair_keys = [k for k in reps if len(k) == 2]
    assert len(pair_keys) == 1
    mi_reps = sn.mi_from_rdms(reps)
    for key, val in mi_reps.items():
        assert abs(val - mi_stored[key]) < 1e-12, key


def test_rdm_checkpoint_resume_after_interrupt():
    G = nx.complete_graph(5)
    net = sn.flat_network(G)
    reference = sn.rdm_structure(net, G, full=True)          # 10 pairs, 5 nodes

    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "k5_full.npz"

        # simulate a kill part-way through: blow up on the 4th pair
        original = sn.rdms._unit_trace
        calls = []

        def exploding(rho):
            calls.append(1)
            if len(calls) > 3:
                raise RuntimeError("simulated interrupt")
            return original(rho)

        sn.rdms._unit_trace = exploding
        try:
            sn.rdm_structure(net, G, full=True, save_path=path,
                             checkpoint_every=1)
            raise AssertionError("the simulated interrupt did not fire")
        except RuntimeError:
            pass
        finally:
            sn.rdms._unit_trace = original

        # the file left behind is a valid, self-consistent set of RDMs
        partial, meta = sn.load_rdms(path)
        assert meta["complete"] is False
        assert 0 < meta["n_pairs"] < 10
        for key, rho in partial.items():
            assert abs(np.trace(rho) - 1) < 1e-12, key
            assert np.allclose(rho, reference[key], atol=1e-12), key
        mi_partial = sn.mi_from_rdms(partial)                # endpoints present
        assert len(mi_partial) == meta["n_pairs"]

        # resuming completes it, and only the missing pairs are contracted
        done = sn.rdm_structure(net, G, full=True, save_path=path,
                                checkpoint_every=1)
        assert set(done) == set(reference)
        for key in reference:
            assert np.allclose(done[key], reference[key], atol=1e-12), key
        back, meta = sn.load_rdms(path)
        assert meta["complete"] is True and meta["n_pairs"] == 10
        assert set(back) == set(reference)

        # a checkpoint of another graph must not be silently mixed in
        try:
            sn.rdm_structure(sn.flat_network(nx.circulant_graph(6, [1, 2])),
                             nx.circulant_graph(6, [1, 2]), save_path=path)
            raise AssertionError("expected a graph-mismatch error")
        except ValueError as exc:
            assert "different graph" in str(exc)


def test_orbit_map_expands_symmetric_rdms():
    G = nx.circulant_graph(6, [1, 2])       # octahedron: vertex- and edge-transitive
    net = sn.flat_network(G)
    reps = sn.rdm_structure(net, G, symmetric=True)

    # one pair orbit + its endpoints, with canonical (smallest) representatives
    assert set(reps) == {(0,), (1,), (0, 1)}

    # the map covers every node and every edge, and points into what is stored
    om = sn.orbit_map(G, reps)
    assert set(om) == {(v,) for v in G.nodes()} | {tuple(sorted(e)) for e in G.edges()}
    assert set(om.values()) <= set(reps)

    # representatives are exact for spectral quantities...
    full = sn.rdm_structure(net, G)
    for key, rep in om.items():
        assert np.allclose(np.linalg.eigvalsh(full[key]),
                           np.linalg.eigvalsh(reps[rep]), atol=1e-12), key

    # ...but are NOT the same matrix (they differ by a local unitary)
    assert np.abs(full[(3,)] - reps[(0,)]).max() > 1e-3

    # so the MI of every edge can be recovered from 3 stored matrices
    mi_expanded = sn.mi_from_rdms(reps, G=G)
    mi_direct = canon(sn.mi_from_graph(G))
    assert set(mi_expanded) == set(mi_direct)
    for key, val in mi_direct.items():
        assert abs(mi_expanded[key] - val) < 1e-12, key

    # same over all node pairs
    reps_full = sn.rdm_structure(net, G, full=True, symmetric=True)
    mi_full = sn.mi_from_rdms(reps_full, G=G, full=True)
    mi_ref = canon(sn.mi_from_graph(G, full=True))
    assert set(mi_full) == set(mi_ref)
    for key, val in mi_ref.items():
        assert abs(mi_full[key] - val) < 1e-12, key


def test_circuit_orderings_and_cost_model():
    # ordering/cost functions need no PennyLane
    G = nx.circulant_graph(8, [1, 3])                 # W(4,2), n=8
    n = G.number_of_nodes()

    order = sn.min_width_order(G, seed=0)
    assert sorted(order) == sorted(G.nodes())
    m = sn.metrics(G, order)

    # identities the cost model claims, on several orderings
    for o in (order, sn.min_depth_order(G), sn.pareto_order(G, 0.3, iterations=2000),
              list(G.nodes())):
        mm = sn.metrics(G, o)
        d = sn.indegrees(G, o)
        assert sum(d.values()) == G.number_of_edges() == 2 * n
        assert mm["qubits"] == 2 * n + sum(1 for v in G if d[v] <= 1)
        assert mm["projections"] == mm["qubits"] - n
        assert mm["two_qubit_gates"] == 9 * n
        assert mm["qubits"] >= 2 * n + 2            # the floor, not 2n+1

    # min_width_order must be no worse than an arbitrary order
    assert m["qubits"] <= sn.metrics(G, list(G.nodes()))["qubits"]


def test_circuit_reproduces_tensor_network_state():
    try:
        import pennylane  # noqa: F401
    except ImportError:
        print("  (pennylane not installed -- circuit test skipped)")
        return

    for G in (nx.complete_graph(5), nx.circulant_graph(6, [1, 2])):
        N = G.number_of_nodes()
        ks = [f"k{i}" for i in range(N)]
        spec = sn.build_circuit(G)

        # the compiler reports its own leg pairing; the network built from it
        # must be the very same state
        net = sn.get_network([sn.singlet()] * G.number_of_edges(),
                             spec["pairs"], sn.get_iota(), N=N)
        ref = np.asarray(sn.contract_state(net).transpose(*ks).data).ravel()
        ref = ref / np.linalg.norm(ref)

        psi = sn.circuit_state(G).ravel()             # already in node order
        assert abs(abs(np.vdot(psi, ref)) - 1) < 1e-10

        # cost model vs the actual compiled circuit
        m = sn.metrics(G, spec["order"])
        assert spec["n_wires"] == m["qubits"]
        assert len(spec["proj"]) == m["projections"]
        assert len(spec["res"]) == N
        assert sorted(spec["res"] + spec["proj"]) == list(range(spec["n_wires"]))
        assert sn.circuit_depth(G, spec["order"]) <= m["depth_model"]

        # flat_network uses a different slot assignment, so the states differ by
        # local unitaries -- MI, the physical invariant, must agree exactly
        mi_circ = _mi_from_vector(psi.reshape([2] * N), N,
                                  [tuple(sorted(e)) for e in G.edges()])
        mi_net = sn.mi_from_graph(G)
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
    sing = sn.singlet().reshape(2, 2)

    spec0 = sn.build_circuit(G)
    hol = {e: su2() for e in spec0["directed"][:3]}
    spec = sn.build_circuit(G, holonomies=hol)
    v, p = sn.projected_state(spec)
    psi = np.transpose(v.reshape([2] * N), np.argsort(spec["order"])).ravel()

    # documented convention: h acts on the leg at the TARGET node of u->v,
    # i.e. L'[i, j] = sum_k h[j, k] L[i, k]  ==  sing @ h.T
    links = [sing @ hol[e].T if e in hol else sing for e in spec["directed"]]
    net = sn.get_network(links, spec["pairs"], sn.get_iota(), N=N)
    ref = np.asarray(sn.contract_state(net).transpose(*ks).data).ravel()
    ref = ref / np.linalg.norm(ref)
    assert abs(abs(np.vdot(psi, ref)) - 1) < 1e-10

    # a non-trivial holonomy must actually change something
    flat, p_flat = sn.projected_state(spec0)
    assert abs(p - p_flat) > 1e-6
    assert abs(np.vdot(psi, sn.circuit_state(G).ravel())) < 1 - 1e-6

    # identity holonomies are a no-op
    ident = sn.circuit_state(G, holonomies={e: np.eye(2) for e in spec0["directed"]})
    assert abs(abs(np.vdot(ident.ravel(), sn.circuit_state(G).ravel())) - 1) < 1e-12


def test_circuit_requested_pairs():
    """build_circuit(pairs=...) prepares the state with any requested slots."""
    from spinnet.circuits import _slot_gate
    from spinnet.network import _resolve_holonomies

    # Slot permutations act on the k qubit by the 2-dim irrep of S_3 = S_4/V_4.
    gates = {}
    for perm in itertools.permutations(range(4)):
        g = _slot_gate(list(perm))
        assert np.allclose(g @ g.T, np.eye(2), atol=1e-12)
        gates.setdefault(tuple(np.round(g, 9).ravel()), []).append(perm)
    assert len(gates) == 6
    assert sorted(gates[(1.0, 0.0, 0.0, 1.0)]) == [
        (0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)]

    try:
        import pennylane  # noqa: F401
    except ImportError:
        print("  (pennylane not installed -- requested-pairs test skipped)")
        return

    rng = np.random.default_rng(11)

    def su2():
        a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
        nrm = np.sqrt(abs(a) ** 2 + abs(b) ** 2)
        a, b = a / nrm, b / nrm
        return np.array([[a, -np.conj(b)], [b, np.conj(a)]])

    sing = sn.singlet()

    def network_state(G, links, pairs, hol):
        """Normalised state of get_network with the given link orientation."""
        mats = [sing if h is None else sing @ np.asarray(h).T
                for h in _resolve_holonomies(G, hol, links)]
        N = G.number_of_nodes()
        net = sn.get_network(mats, pairs, sn.get_iota(), N=N)
        ks = [f"k{i}" for i in range(N)]
        psi = np.asarray(sn.contract_state(net).transpose(*ks).data).ravel()
        return psi / np.linalg.norm(psi)

    loops = nx.MultiGraph([(0, 0), (0, 1), (0, 2), (1, 2), (1, 2), (1, 3),
                           (2, 3), (3, 3)])
    # ring(10) compiles with blocks A, C, E only and still matches no edge list.
    for G in (nx.complete_graph(5), sn.ring(10), loops):
        N = G.number_of_nodes()
        links = (list(G.edges(keys=True)) if G.is_multigraph()
                 else list(G.edges()))
        req = sn.edges_to_pairs(G.edges())
        # a random slot assignment besides the edge-list one
        perm = {v: rng.permutation(4) for v in G}
        shuffled = [tuple(4 * (x // 4) + perm[x // 4][x % 4] for x in p)
                    for p in req]
        for hol in (None, {e: su2() for e in links[:3]}):
            spec0 = sn.build_circuit(G, holonomies=hol)
            _, p0 = sn.projected_state(spec0)
            assert spec0["slot_gates"] == {}
            for pairs in (req, shuffled):
                spec = sn.build_circuit(G, holonomies=hol, pairs=pairs)
                v, p = sn.projected_state(spec)
                psi = np.transpose(v.reshape([2] * N),
                                   np.argsort(spec["order"])).ravel()
                # same wires and postselection probability as without pairs
                assert spec["n_wires"] == spec0["n_wires"]
                assert abs(p - p0) < 1e-10
                assert len(spec["slot_gates"]) <= N
                # exactly the network built from the reported pairs ...
                ref = network_state(G, spec["directed"], spec["pairs"], hol)
                assert np.allclose(psi, ref, atol=1e-10)
                # ... which is the requested one, up to (-1)^(reversed links)
                r = sum(d[:2] != e[:2] for d, e in zip(spec["directed"], links))
                ref = network_state(G, links, pairs, hol)
                assert np.allclose(psi, (-1) ** r * ref, atol=1e-10)
        # circuit_state takes pairs too and matches flat_network
        flat = network_state(G, links, req, None)
        assert abs(abs(np.vdot(flat, sn.circuit_state(G, pairs=req).ravel())) - 1) < 1e-10

    G = nx.complete_graph(5)
    req = sn.edges_to_pairs(G.edges())
    depth0 = sn.circuit_depth(G)
    assert depth0 <= sn.circuit_depth(G, pairs=req) <= depth0 + 1
    # two legs swapped between links keep "every leg once" but break the links
    bad = [(req[0][0], req[1][1]), (req[1][0], req[0][1])] + req[2:]
    for pairs in (req[:-1], [req[0]] * len(req), bad):
        try:
            sn.build_circuit(G, pairs=pairs)
        except ValueError:
            pass
        else:
            raise AssertionError("an invalid pairs list must raise")


def test_get_state_tensor_axis_order_at_n_ge_10():
    """Axes of the dense state must follow NODE order, not string order.

    `sorted(net.outer_inds())` is lexicographic, so from N = 11 on it puts
    'k10' between 'k1' and 'k2' and silently permutes the state's axes.
    """
    from spinnet.network import contract_state, index_sort_key

    assert sorted(["k0", "k10", "k2", "m3_4", "m12_4"], key=index_sort_key) == \
        ["k0", "k2", "k10", "m3_4", "m12_4"]

    for n in (5, 12):
        G = nx.random_regular_graph(4, n, seed=1)
        net = sn.flat_network(G)
        v = sn.get_state_tensor(net)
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

    from spinnet.engine import Wigner4j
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

    from spinnet.engine import Holonomy, SpinNetwork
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
        snet = SpinNetwork(conn, [spins[i] for i in order], [hol[e] for e in conn])
        # every input edge carries the spin and holonomy it was given
        for e, i in zip(conn, order):
            assert snet.G[e[0]][e[1]]['spin'] == spins[i]
            assert snet.G[e[0]][e[1]]['h'] is hol[e]
        psi = np.asarray(snet.state_vector(), dtype=complex)
        assert psi.size == 2 ** 5         # two-dimensional intertwiners
        psi = psi.reshape((2,) * 5)       # state_vector is flat, node order
        ent = _node_entropies(psi)
        if reference is None:
            reference = ent
        # reordering the input only relabels slots: local unitaries per node
        for k in reference:
            assert abs(ent[k] - reference[k]) < 1e-10, (trial, k)


# ---------------------------------------------------------------------------
# Multigraphs: parallel links and self-loops
# ---------------------------------------------------------------------------
def _k5_minus_edge(offset=0, missing=(0, 1)):
    """Edges of K5 minus one edge on nodes offset..offset+4."""
    a, b = missing
    return [(offset + i, offset + j) for i, j in itertools.combinations(range(5), 2)
            if (i, j) != (a, b)]


def _multigraph(edges):
    G = nx.MultiGraph()
    G.add_nodes_from(range(1 + max(max(e) for e in edges)))
    G.add_edges_from(edges)
    return G


K5_EDGE_MI_EXACT = 0.1226129357033865


def test_edges_to_pairs_self_loops_and_parallel_links():
    # a self-loop takes two different slots of its node
    assert sn.edges_to_pairs([(0, 0), (0, 0)]) == [(0, 1), (2, 3)]
    # dipole: four parallel links
    assert sn.edges_to_pairs([(0, 1)] * 4) == [(0, 4), (1, 5), (2, 6), (3, 7)]
    # simple graphs unchanged
    assert sn.edges_to_pairs([(0, 1), (0, 4), (0, 3), (0, 2), (1, 2), (1, 4), (1, 3),
                              (2, 4), (2, 3), (3, 4)])[:3] == [(0, 4), (1, 16), (2, 12)]
    # every slot exactly once
    G = _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1))
    slots = sorted(x for p in sn.edges_to_pairs(G.edges(), N=6) for x in p)
    assert slots == list(range(24))


def test_check_four_valent_and_adjacent_pairs():
    sn.check_four_valent(nx.complete_graph(5))
    for bad in (nx.cycle_graph(5), nx.relabel_nodes(nx.complete_graph(5), {0: 7})):
        try:
            sn.check_four_valent(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    G = _multigraph([(0, 1)] * 3 + [(0, 2), (1, 3)] + _k5_minus_edge(2, missing=(0, 1)))
    sn.check_four_valent(G)
    pairs = sn.adjacent_pairs(G)
    assert pairs.count((0, 1)) == 1 and len(pairs) == len(set(pairs))
    assert all(u != v for u, v in pairs)
    K5 = nx.complete_graph(5)
    assert sn.adjacent_pairs(K5) == list(K5.edges())       # simple: unchanged
    assert sn.is_simple(K5) and not sn.is_simple(G)


def test_dipole_is_maximally_entangled():
    G = _multigraph([(0, 1)] * 4)
    for fn in (sn.mi_from_graph, sn.mi_from_graph_symmetric):
        mi = fn(G)
        assert list(mi) == [(0, 1)] and abs(mi[(0, 1)] - 2) < 1e-12
    assert sn.is_vertex_transitive(G) and sn.is_edge_transitive(G)


def test_self_loop_node_is_pure_and_acts_as_a_link():
    # node 0 has a self-loop and links to 1, 2; nodes 1..5 form K5 minus (1, 2)
    G = _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1))
    plain = sn.mi_from_graph(G, full=True)
    sym = sn.mi_from_graph_symmetric(G, full=True)
    net_path = sn.mutual_information_structure(sn.flat_network(G), G, full=True, dense_max_n=0)
    for k in plain:
        assert abs(plain[k] - sym[k]) < 1e-10 and abs(plain[k] - net_path[k]) < 1e-10, k
        if 0 in k:
            assert abs(plain[k]) < 1e-12, k                     # uncorrelated
        else:
            assert abs(plain[k] - K5_EDGE_MI_EXACT) < 1e-12, k   # the rest is K5
    rdms = sn.rdm_structure(sn.flat_network(G), G)
    rho0 = rdms[(0,)]
    assert abs(np.trace(rho0 @ rho0).real - 1) < 1e-12           # pure


def test_two_link_reduction_matches_reduced_multigraph():
    # graph (12,1543): {0,3,5,7,9} = K5 minus (7,9), attached by 9-2 and 7-10
    edges = [(0, 3), (0, 5), (0, 7), (0, 9), (1, 4), (1, 6), (1, 8), (1, 11), (2, 6),
             (2, 8), (2, 9), (2, 10), (3, 5), (3, 7), (3, 9), (4, 8), (4, 10), (4, 11),
             (5, 7), (5, 9), (6, 10), (6, 11), (7, 10), (8, 11)]
    G = nx.Graph(edges)
    full = sn.mi_from_graph(G, full=True)
    rest = [1, 2, 4, 6, 8, 10, 11]
    idx = {v: i for i, v in enumerate(rest)}
    red = [(idx[u], idx[v]) for u, v in edges if u in idx and v in idx] + [(idx[2], idx[10])]
    R = _multigraph(red)
    reduced = sn.mi_from_graph(R, full=True)
    for a, b in itertools.combinations(rest, 2):
        assert abs(full[(a, b)] - reduced[(idx[a], idx[b])]) < 1e-12, (a, b)
    assert abs(full[(2, 10)] - 1.0814635967629906) < 1e-12
    block = [0, 3, 5, 7, 9]
    for a in block:
        for b in rest:
            assert abs(full[tuple(sorted((a, b)))]) < 1e-12


def test_cut_vertex_is_pure():
    # node 0 hangs between two copies of K5 minus an edge (simple graph, N = 11)
    edges = ([(0, 1), (0, 2), (0, 6), (0, 7)] + _k5_minus_edge(1) + _k5_minus_edge(6))
    G = nx.Graph(edges)
    assert list(nx.articulation_points(G)) == [0]
    rdms = sn.rdm_structure(sn.flat_network(G), G, full=True)
    assert abs(np.trace(rdms[(0,)] @ rdms[(0,)]).real - 1) < 1e-12
    mi = sn.mi_from_rdms(rdms)
    assert max(abs(v) for (a, b), v in mi.items() if (a < 6) != (b < 6) or 0 in (a, b)) < 1e-12


def test_multigraph_automorphisms_respect_multiplicities():
    # C4 with links 0-1 and 2-3 tripled: the underlying simple graph C4 is
    # edge-transitive, the multigraph is not (triple vs single links)
    G = _multigraph([(0, 1)] * 3 + [(1, 2)] + [(2, 3)] * 3 + [(3, 0)])
    assert sn.is_vertex_transitive(G) and not sn.is_edge_transitive(G)
    assert sn.is_edge_transitive(nx.cycle_graph(4))
    # doubled C4: every link doubled, symmetric like C4
    D = _multigraph([(i, (i + 1) % 4) for i in range(4)] * 2)
    assert sn.is_vertex_transitive(D) and sn.is_edge_transitive(D)
    # plain and symmetry-reduced pipelines agree, also on all pairs and via RDMs
    for H in (G, D, _multigraph([(0, 1)] * 3 + [(0, 2), (1, 3)] + _k5_minus_edge(2))):
        a = sn.mi_from_graph(H, full=True)
        b = sn.mi_from_graph_symmetric(H, full=True)
        rd = sn.rdm_structure(sn.flat_network(H), H, full=True, symmetric=True)
        c = sn.mi_from_rdms(rd, G=H, full=True)
        for k in a:
            assert abs(a[k] - b[k]) < 1e-10 and abs(a[k] - c[k]) < 1e-10, k


def test_rdm_files_store_multigraphs():
    G = _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "loop.npz")
        rdms = sn.rdm_structure(sn.flat_network(G), G, save_path=path)
        loaded, meta = sn.load_rdms(path)
        assert meta["multigraph_edges"] == [list(e) for e in G.edges()]
        assert "graph6" not in meta and meta["complete"]
        for k in rdms:
            assert np.allclose(loaded[k], rdms[k])
        # resuming with a different graph is refused
        H = _multigraph([(0, 1)] * 3 + [(0, 2), (1, 3)] + _k5_minus_edge(2))
        try:
            sn.rdm_structure(sn.flat_network(H), H, save_path=path)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for a different graph")


def test_engine_multigraph_matches_flat_state():
    try:
        import sympy  # noqa: F401
    except ImportError:
        print("  (sympy not installed -- engine multigraph test skipped)")
        return
    from sympy import Rational

    from spinnet.engine import Holonomy, SpinNetwork
    edges = [(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1)
    j = Rational(1, 2)
    snet = SpinNetwork(edges, [j] * len(edges), [Holonomy(j, 1, 0) for _ in edges])
    assert snet.G.is_multigraph()
    psi = np.asarray(snet.state_vector(), dtype=complex).reshape((2,) * 6)
    pairs = list(itertools.combinations(range(6), 2))
    mi_engine = _mi_from_vector(psi, 6, pairs)
    mi_flat = sn.mi_from_graph(_multigraph(edges), full=True)
    for k in pairs:
        assert abs(mi_engine[k] - mi_flat[k]) < 1e-10, k


def test_circuit_multigraph_and_loops():
    try:
        import pennylane  # noqa: F401
    except ImportError:
        print("  (pennylane not installed -- circuit multigraph test skipped)")
        return
    D = _multigraph([(i, (i + 1) % 4) for i in range(4)] * 2)     # doubled C4
    spec = sn.build_circuit(D)
    m = sn.metrics(D, spec["order"])
    assert spec["n_wires"] == m["qubits"]
    assert sorted(spec["res"] + spec["proj"]) == list(range(spec["n_wires"]))
    assert len(set(spec["directed"])) == D.number_of_edges()       # links distinct
    psi = sn.circuit_state(D)
    pairs = list(itertools.combinations(range(4), 2))
    mi_c = _mi_from_vector(psi, 4, pairs)
    mi_f = sn.mi_from_graph(D, full=True)
    for k in pairs:
        assert abs(mi_c[k] - mi_f[k]) < 1e-10, k
    # the network built from the compiler's own pairing is the same state
    net = sn.get_network([sn.singlet()] * D.number_of_edges(), spec["pairs"], sn.get_iota(), N=4)
    ref = np.asarray(sn.contract_state(net).transpose(*[f"k{i}" for i in range(4)]).data).ravel()
    assert abs(abs(np.vdot(psi.ravel(), ref / np.linalg.norm(ref))) - 1) < 1e-10


def _circuit_matches_network(G, order=None, holonomies=None):
    """The compiled state equals the network built from the compiler's own
    pairing, and the cost model counts its wires; returns the spec."""
    from spinnet.network import _resolve_holonomies
    N = G.number_of_nodes()
    spec = sn.build_circuit(G, order=order, holonomies=holonomies)
    assert spec["n_wires"] == sn.metrics(G, spec["order"])["qubits"]
    assert sorted(spec["res"] + spec["proj"]) == list(range(spec["n_wires"]))
    hs = _resolve_holonomies(G, holonomies, spec["directed"])
    links = [sn.singlet() if h is None else sn.singlet() @ h.T for h in hs]
    net = sn.get_network(links, spec["pairs"], sn.get_iota(), N=N)
    ref = np.asarray(sn.contract_state(net).transpose(*[f"k{i}" for i in range(N)]).data)
    psi = sn.circuit_state(G, order=spec["order"], holonomies=holonomies)
    assert _same_state(psi.ravel(), ref.ravel() / np.linalg.norm(ref))
    return spec


def test_circuit_self_loops():
    try:
        import pennylane as qml
    except ImportError:
        print("  (pennylane not installed -- circuit self-loop test skipped)")
        return
    # node 0 has a self-loop and links to 1, 2; nodes 1..5 form K5 minus (1, 2)
    L = _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1))
    # the loop node with 0, 1 and 2 links from earlier nodes: blocks C, D, E
    for order, block in (([0, 1, 2, 3, 4, 5], "C"), ([1, 0, 2, 3, 4, 5], "D"),
                         ([1, 2, 0, 3, 4, 5], "E"), ([1, 2, 3, 4, 5, 0], "E")):
        spec = _circuit_matches_network(L, order)
        assert spec["types"][0] == block and sn.indegrees(L, order)[0] == "ABCDE".index(block)
        assert list(spec["loop_wires"]) == [(0, 0, 0)]
        assert spec["pairs"][spec["directed"].index((0, 0, 0))] == tuple(
            4 * 0 + s for s in spec["slot"][((0, 0, 0), 0)])
    # default order, MI against the tensor network: node 0 is uncorrelated
    psi = sn.circuit_state(L)
    pairs = list(itertools.combinations(range(6), 2))
    mi_c = _mi_from_vector(psi, 6, pairs)
    mi_f = sn.mi_from_graph(L, full=True)
    for k in pairs:
        assert abs(mi_c[k] - mi_f[k]) < 1e-10, k
    # the cost model counts the queued gates, and every order gives a block
    m = sn.metrics(L, [1, 0, 2, 3, 4, 5])
    with qml.tape.QuantumTape() as tape:
        sn.build_circuit(L, order=[1, 0, 2, 3, 4, 5])["circuit"]()
    assert m["two_qubit_gates"] == sum(len(op.wires) == 2 for op in tape.operations)
    assert m["one_qubit_gates"] == sum(len(op.wires) == 1 for op in tape.operations)
    assert sn.metrics(L, sn.min_width_order(L))["qubits"] == 2 * 6 + 1 + 1
    assert sorted(sn.min_depth_order(L)) == list(range(6))
    # two loops on one node (N = 1), and two loop nodes joined by a double link
    _circuit_matches_network(_multigraph([(0, 0), (0, 0)]))
    D = _multigraph([(0, 0), (0, 1), (0, 1), (1, 1)])
    for order in ([0, 1], [1, 0]):
        _circuit_matches_network(D, order)
    # a holonomy on a loop acts on its target end; alone it rescales the state
    # by tr(h)/2, so the postselection probability scales by |tr(h)/2|^2
    rng = np.random.default_rng(7)
    h = _su2(rng)
    for order in ([0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]):
        _circuit_matches_network(L, order, {(0, 0, 0): h})
        _, p0 = sn.projected_state(sn.build_circuit(L, order=order))
        _, p1 = sn.projected_state(sn.build_circuit(L, order=order, holonomies={(0, 0, 0): h}))
        assert abs(p1 / p0 - abs(np.trace(h) / 2) ** 2) < 1e-10
    _circuit_matches_network(L, [1, 2, 3, 0, 4, 5],
                             {(0, 0, 0): _su2(rng), (0, 1): _su2(rng), (3, 4): _su2(rng)})


# ---------------------------------------------------------------------------
# Concurrence (spinnet.entanglement)
# ---------------------------------------------------------------------------
def _concurrence_reference(rho):
    """Independent textbook formula: eigenvalues of rho rho~ (non-Hermitian)."""
    rho = rho / np.trace(rho)
    yy = np.kron(np.array([[0, -1j], [1j, 0]]), np.array([[0, -1j], [1j, 0]]))
    r = rho @ yy @ rho.conj() @ yy
    lam = np.sqrt(np.clip(np.sort(np.linalg.eigvals(r).real)[::-1], 0, None))
    return max(0.0, lam[0] - lam[1] - lam[2] - lam[3])


def _random_u2(rng):
    q, r = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    return q * (np.diag(r) / abs(np.diag(r)))


def test_concurrence_from_rho_known_states():
    bell = np.array([0, 1, -1, 0]) / np.sqrt(2)
    assert abs(sn.concurrence_from_rho(np.outer(bell, bell)) - 1) < 1e-12
    assert sn.concurrence_from_rho(np.diag([0.5, 0, 0, 0.5])) < 1e-12     # classical
    assert sn.concurrence_from_rho(np.eye(4) / 4) < 1e-12                 # product
    for p in (0.2, 1 / 3, 0.5, 0.9):                                       # Werner states
        rho = p * np.outer(bell, bell) + (1 - p) * np.eye(4) / 4
        assert abs(sn.concurrence_from_rho(rho) - max(0, (3 * p - 1) / 2)) < 1e-12
        assert abs(sn.concurrence_from_rho(7.3 * rho) - max(0, (3 * p - 1) / 2)) < 1e-12
    try:
        sn.concurrence_from_rho(np.eye(2) / 2)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a non-4x4 matrix")
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        c = sn.concurrence_from_rho(rho)
        assert abs(c - _concurrence_reference(rho)) < 1e-10
        u = np.kron(_random_u2(rng), _random_u2(rng))                    # local unitary
        assert abs(sn.concurrence_from_rho(u @ rho @ u.conj().T) - c) < 1e-10


def test_concurrence_known_graphs():
    assert max(sn.concurrence_from_graph(nx.complete_graph(5), full=True).values()) < 1e-12
    g70 = nx.Graph([(0, 3), (0, 4), (0, 5), (0, 6), (1, 3), (1, 4), (1, 5), (1, 6),
                    (2, 3), (2, 4), (2, 5), (2, 6), (3, 5), (4, 6)])       # graph (7,0)
    assert abs(max(sn.concurrence_from_graph(g70).values()) - 1 / 7) < 1e-12
    assert abs(sn.concurrence_from_graph(_multigraph([(0, 1)] * 4))[(0, 1)] - 1) < 1e-12
    triple = _multigraph([(0, 1)] * 3 + [(0, 2), (1, 3)] + _k5_minus_edge(2))
    assert abs(sn.concurrence_from_graph(triple)[(0, 1)] - 1) < 1e-12
    w62 = nx.circulant_graph(12, [1, 5])                    # twins i, i+6: entangled
    c = sn.concurrence_from_graph_symmetric(w62, full=True)
    assert abs(c[(0, 6)] - 0.0270) < 5e-4
    assert max(v for (a, b), v in c.items() if (b - a) % 12 != 6) < 1e-12
    net = sn.flat_network(g70)
    pair = max(sn.concurrence_from_graph(g70).items(), key=lambda kv: kv[1])[0]
    assert abs(sn.concurrence(net, *pair) - 1 / 7) < 1e-12


def test_concurrence_pipelines_agree():
    graphs = [nx.complete_graph(5), nx.circulant_graph(12, [1, 5]),
              _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1)),
              _multigraph([(0, 1)] * 3 + [(0, 2), (1, 3)] + _k5_minus_edge(2))]
    for G in graphs:
        net = sn.flat_network(G)
        for full in (False, True):
            plain = sn.concurrence_structure(net, G, full=full)
            sym = sn.concurrence_structure_symmetric(net, G, full=full)
            netpath = sn.concurrence_structure(net, G, full=full, dense_max_n=0)
            assert list(plain) == list(sn.mutual_information_structure(net, G, full=full))
            assert list(sym) == list(plain)
            rd = sn.rdm_structure(net, G, full=full)
            rd_sym = sn.rdm_structure(net, G, full=full, symmetric=True)
            from_rd = sn.concurrence_from_rdms(rd)
            from_rd_sym = sn.concurrence_from_rdms(rd_sym, G=G, full=full)
            for k, v in plain.items():
                kc = tuple(sorted(k))
                assert abs(v - sym[k]) < 1e-10, (k, v, sym[k])
                assert abs(v - netpath[k]) < 1e-10, (k, v, netpath[k])
                assert abs(v - from_rd[kc]) < 1e-10
                assert abs(v - from_rd_sym[kc]) < 1e-10


def test_log_negativity_known_states():
    bell = np.array([0, 1, -1, 0]) / np.sqrt(2)
    assert abs(sn.log_negativity_from_rho(np.outer(bell, bell), [0]) - 1) < 1e-12
    assert abs(sn.log_negativity_from_rho(np.outer(bell, bell), [1]) - 1) < 1e-12
    assert sn.log_negativity_from_rho(np.eye(4) / 4, [0]) < 1e-12
    rng = np.random.default_rng(2)
    for _ in range(10):
        # two qubits: E_N > 0 exactly when the concurrence is > 0
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        w = rng.uniform(0, 1)
        rho = w * a @ a.conj().T / np.trace(a @ a.conj().T).real + (1 - w) * np.eye(4) / 4
        assert (sn.log_negativity_from_rho(rho, [0]) > 1e-10) == (sn.concurrence_from_rho(rho) > 1e-10)
        # pure state of 1 + 2 qubits: E_N = Renyi-1/2 entropy of the single qubit
        v = rng.normal(size=8) + 1j * rng.normal(size=8)
        v /= np.linalg.norm(v)
        p = np.linalg.eigvalsh(v.reshape(2, 4) @ v.reshape(2, 4).conj().T)
        renyi_half = 2 * np.log2(np.sqrt(np.clip(p, 0, None)).sum())
        assert abs(sn.log_negativity_from_rho(np.outer(v, v.conj()), [0]) - renyi_half) < 1e-10
        assert abs(sn.log_negativity_from_rho(np.outer(v, v.conj()), [1, 2]) - renyi_half) < 1e-10
    for bad in (([0], [0]), ([], [1])):
        try:
            sn.log_negativity(sn.flat_network(nx.complete_graph(5)), *bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_log_negativity_on_graphs():
    G = nx.complete_graph(5)
    net = sn.flat_network(G)
    psi = sn.contract_state(net)
    # a node is not entangled with any single neighbour, but with two of them
    assert sn.log_negativity(net, [0], [1]) < 1e-12
    assert abs(sn.log_negativity(net, [0], [1, 2]) - 0.391444606807) < 1e-9
    # in K5 the four neighbours are the rest: pure state, E_N = Renyi-1/2 = 1 bit
    assert abs(sn.log_negativity(net, [0], [1, 2, 3, 4]) - 1) < 1e-10
    for H in (G, nx.circulant_graph(12, [1, 5]),
              _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1))):
        nt = sn.flat_network(H)
        ps = sn.contract_state(nt)
        groups = [([0], [1]), ([0], [1, 2]), ([0, 1], [2, 3]), ([1], [0, 2, 3])]
        for A, B in groups:
            e1 = sn.log_negativity(nt, A, B)
            e2 = sn.log_negativity_from_state(ps, A, B)
            e3 = sn.log_negativity(nt, B, A)                    # symmetric in A, B
            assert abs(e1 - e2) < 1e-10 and abs(e1 - e3) < 1e-10, (A, B, e1, e2, e3)
        # pairs: E_N > 0 exactly where the concurrence is > 0
        conc = sn.concurrence_from_graph(H, full=True)
        for (a, b), c in conc.items():
            assert (sn.log_negativity_from_state(ps, [a], [b]) > 1e-10) == (c > 1e-10)
    # a node with a self-loop is pure: no entanglement with anything
    L = _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1))
    assert sn.log_negativity(sn.flat_network(L), [0], [1, 2, 3, 4, 5]) < 1e-12


def test_draw_pair_structure():
    import warnings

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = nx.complete_graph(5)
    mi = sn.mi_from_graph(G)
    sn.draw_pair_structure(G, mi, scale=20)
    sn.draw_pair_structure(G, sn.concurrence_from_graph(G, full=True), full=True,
                           pos=nx.circular_layout(G))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sn.draw_mi_graph(G, mi)                         # deprecated aliases still work
        assert sn.stats_of_mi(mi) == sn.pair_stats(mi)
    assert sum(issubclass(x.category, DeprecationWarning) for x in w) == 2
    plt.close("all")


def test_pair_structure_to_json():
    import json
    import tempfile
    import warnings
    G = nx.complete_graph(5)
    mi = sn.mi_from_graph(G)
    with tempfile.TemporaryDirectory() as d:
        path = sn.pair_structure_to_json(sn.concurrence_from_graph(G, full=True), 5, 3,
                                         full=True, folder=d, quantity="concurrence")
        assert path == f"{d}/concurrence_full_graph_N5_index3.json"
        assert len(json.load(open(path))) == 10
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sn.mi_to_json(mi, N=5, gi=0, folder=d)      # old name, old filename
        rec = json.load(open(f"{d}/mi_graph_N5_index0.json"))
        assert [(r["source"], r["target"]) for r in rec] == list(mi)
        assert all(r["weight"] == mi[(r["source"], r["target"])] for r in rec)


def test_region_structure():
    G = nx.circulant_graph(16, [1, 7])                      # W(8,2), twins i, i+8
    net = sn.flat_network(G)
    psi = sn.contract_state(net)
    regs = [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15]]
    en, S = sn.region_structure(net, G, regs)
    assert set(en) == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
    for (i, j), v in en.items():
        assert abs(v - sn.log_negativity_from_state(psi, regs[i], regs[j])) < 1e-10
    for i, R in enumerate(regs):
        assert abs(S[i] - sn.entropy_from_state(psi, R)) < 1e-10
    # rotation symmetry: neighbouring regions equal, opposite regions equal
    assert abs(en[(0, 1)] - en[(2, 3)]) < 1e-10 and en[(0, 1)] > 100 * en[(0, 2)]
    # network path and the graph wrapper agree with the dense path
    en0, S0 = sn.region_structure(net, G, regs, dense_max_n=0)
    en1, S1 = sn.region_structure_from_graph(G, regs)
    for k in en:
        assert abs(en[k] - en0[k]) < 1e-10 and abs(en[k] - en1[k]) < 1e-10
    for k in S:
        assert abs(S[k] - S0[k]) < 1e-10 and abs(S[k] - S1[k]) < 1e-10
    # MI between regions == mutual_info; a callable quantity; regions need not cover G
    mi, _ = sn.region_structure(net, G, regs[:2], quantity="mi", entropies=False)
    assert abs(mi[(0, 1)] - sn.mutual_info(net, regs[0], regs[1])) < 1e-10
    tr, ent = sn.region_structure(net, G, regs[:3], entropies=False,
                                  quantity=lambda rho, pa, pb: len(pa) + 10 * len(pb))
    assert tr == {(0, 1): 44, (0, 2): 44, (1, 2): 44} and ent == {}
    # K5: one node vs two others; a region larger than half the graph has its
    # entropy computed from the complement
    K = nx.complete_graph(5)
    psi5 = sn.contract_state(sn.flat_network(K))
    en5, S5 = sn.region_structure_from_graph(K, [[0], [1, 2]])
    assert abs(en5[(0, 1)] - 0.391444606807) < 1e-9
    _, S5 = sn.region_structure_from_graph(K, [[4], [1, 2, 3]])
    assert abs(S5[1] - sn.entropy_from_state(psi5, [1, 2, 3])) < 1e-10
    assert abs(S5[1] - sn.entropy_from_state(psi5, [0, 4])) < 1e-10
    for bad in ([[0, 1], [1, 2]], [[0], []], [[0], [99]]):
        try:
            sn.region_structure(net, G, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")
    for kw in ({"max_sites": 6}, {"quantity": "concurrence"}):
        try:
            sn.region_structure(net, G, regs, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kw}")


def test_draw_region_structure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = nx.circulant_graph(16, [1, 7])
    regs = [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15]]
    en, S = sn.region_structure_from_graph(G, regs)
    ax = sn.draw_region_structure(G, regs, en, S, pos=nx.circular_layout(G))
    assert ax is not None
    sn.draw_region_structure(G, regs[:2], {(0, 1): en[(0, 1)]}, show_graph=False,
                             edge_labels=False)
    plt.close("all")


def test_geometry_operators():
    import itertools as it
    d = {k: sn.dot_operator(*k) for k in it.combinations(range(4), 2)}
    for a in range(4):
        closure = sum(d[tuple(sorted((a, b)))] for b in range(4) if b != a)
        assert np.abs(closure + 0.75 * np.eye(2)).max() < 1e-12          # -j(j+1)
    for (a, b), (c, e) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        assert np.abs(d[(a, b)] - d[(c, e)]).max() < 1e-12            # complementary pairs
    for k in d:
        op = sn.cos_dihedral_operator(*k)
        assert np.abs(op - op.conj().T).max() < 1e-12
        assert abs(np.trace(op).real / 2 - 1 / 3) < 1e-12              # regular tetrahedron
    q = sn.oriented_volume_operator()
    assert np.allclose(np.linalg.eigvalsh(q), [-np.sqrt(3) / 4, np.sqrt(3) / 4])
    assert np.abs(sn.oriented_volume_operator((1, 2, 3)) + q).max() < 1e-12
    assert np.abs(sn.oriented_volume_operator((1, 0, 2)) + q).max() < 1e-12
    v = sn.volume_operator()                                            # sharp for j = 1/2
    assert np.abs(v - np.sqrt(2) / 3 * np.sqrt(np.sqrt(3) / 4) * np.eye(2)).max() < 1e-12
    f = sn.geometric_frame()
    gram = np.array([[np.trace(a @ b).real / 2 for b in f] for a in f])
    assert np.abs(gram - np.eye(3)).max() < 1e-12
    assert all(np.abs(e @ e - np.eye(2)).max() < 1e-12 for e in f)
    try:
        from spinnet.engine import Wigner4j
    except ImportError:
        print("  (j = 1 part skipped: sympy not installed)")
        return
    iota1 = np.array(Wigner4j(1, 1, 1, 1).tensor_numeric(), dtype=complex)
    closure = sum(sn.dot_operator(0, b, iota1, two_j=2) for b in (1, 2, 3))
    assert np.abs(closure + 2 * np.eye(3)).max() < 1e-10
    assert abs(np.trace(sn.cos_dihedral_operator(0, 1, iota1, two_j=2)).real / 3 - 1 / 3) < 1e-12
    assert np.allclose(np.linalg.eigvalsh(sn.oriented_volume_operator((0, 1, 2), iota1, 2)),
                       [-np.sqrt(3), 0, np.sqrt(3)])


def test_geometry_known_values():
    K = sn.geometric_structure_from_graph(nx.complete_graph(5))
    for v in K.values():
        assert np.allclose(v["shape_shape"], [2 / 7, 2 / 7]) and abs(v["volume_volume"] - 1 / 7) < 1e-12
        assert v["mixed"] < 1e-12
    T = sn.geometric_structure_from_graph(
        nx.convert_node_labels_to_integers(nx.cartesian_product(nx.cycle_graph(3), nx.cycle_graph(3)),
                                           ordering="sorted"))
    for v in T.values():      # paper-repo reference values (correlations.json)
        assert np.allclose(v["shape_shape"], [0.37512906846240196, 0.08686868686868693], atol=1e-10)
        assert abs(v["volume_volume"] - 0.04646464646464651) < 1e-10
    node = sn.node_geometry_structure(sn.flat_network(nx.complete_graph(5)), nx.complete_graph(5))
    assert all(abs(x - 1 / 3) < 1e-12 for x in node[0]["cos_dihedral"].values())
    assert abs(node[0]["Q"]) < 1e-12 and abs(node[0]["Q_spread"] - np.sqrt(3) / 4) < 1e-12


def test_geometry_independent_of_edge_order():
    rng = np.random.default_rng(5)
    graphs = [nx.complete_graph(5), nx.circulant_graph(12, [1, 5]),
              nx.random_regular_graph(4, 10, seed=3)]
    for G in graphs:
        ref = sn.geometric_structure_from_graph(G, full=True)
        edges = list(G.edges())
        for _ in range(3):
            order = rng.permutation(len(edges))
            H = nx.Graph()
            H.add_nodes_from(range(G.number_of_nodes()))
            H.add_edges_from([edges[i][::rng.choice([1, -1])] for i in order])
            got = sn.geometric_structure_from_graph(H, full=True)
            for (a, b), v in got.items():
                r = ref[(a, b)] if (a, b) in ref else ref[(b, a)]
                assert np.allclose(v["shape_shape"], r["shape_shape"], atol=1e-10)
                assert abs(v["volume_volume"] - r["volume_volume"]) < 1e-10
                assert abs(v["mixed"] - r["mixed"]) < 1e-10


def test_geometry_pipelines_agree():
    graphs = [nx.circulant_graph(12, [1, 5]),
              _multigraph([(0, 0), (0, 1), (0, 2)] + _k5_minus_edge(1)),
              _multigraph([(0, 1), (0, 1), (1, 2), (1, 2), (2, 3), (2, 3), (3, 0), (3, 0)])]
    for G in graphs:
        net = sn.flat_network(G)
        for full in (False, True):
            plain = sn.geometric_structure(net, G, full=full)
            sym = sn.geometric_structure(net, G, full=full, symmetric=True)
            netp = sn.geometric_structure(net, G, full=full, dense_max_n=0)
            assert list(plain) == list(sym) == list(netp) == sn.adjacent_pairs(G, full=full)
            for k in plain:
                for other in (sym[k], netp[k]):
                    assert np.allclose(plain[k]["shape_shape"], other["shape_shape"], atol=1e-10)
                    assert abs(plain[k]["volume_volume"] - other["volume_volume"]) < 1e-10
        sh = sn.geometric_structure(net, G, quantity="shape")
        assert all(abs(sh[k] - plain_v["shape_shape"][0]) < 1e-12
                   for k, plain_v in sn.geometric_structure(net, G).items())
    try:
        sn.geometric_structure_from_graph(nx.complete_graph(5), quantity="area")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_dihedral_correlation_matches_direct_computation():
    G = nx.random_regular_graph(4, 10, seed=11)
    net = sn.flat_network(G)
    psi = sn.contract_state(net)
    slots = sn.link_slots(G)
    v, w = 2, 7
    ev, fw = slots[v][:2], slots[w][1:3]
    got = sn.dihedral_correlation(net, G, v, ev, w, fw)
    # direct: operators on the two qubits, in the row order of rho_from_state (sorted nodes)
    a_op = sn.cos_dihedral_operator(0, 1)
    b_op = sn.cos_dihedral_operator(1, 2)
    rho = sn.rho_from_state(psi, [v, w])
    rho = rho / np.trace(rho).real
    ra = np.einsum('ijkj->ik', rho.reshape(2, 2, 2, 2))
    rb = np.einsum('ijil->jl', rho.reshape(2, 2, 2, 2))
    direct = (np.trace(rho @ np.kron(a_op, b_op)).real
              - np.trace(ra @ a_op).real * np.trace(rb @ b_op).real)
    assert abs(got - direct) < 1e-12
    assert abs(sn.dihedral_correlation(net, G, w, fw, v, ev) - got) < 1e-12       # swap nodes
    assert abs(sn.dihedral_correlation(net, G, v, ev, w, fw, dense_max_n=0) - got) < 1e-10
    for bad in ((v, (ev[0], fw[0]), w, fw), (v, ev, v, ev)):
        try:
            sn.dihedral_correlation(net, G, *bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    # across a two-link cut the state factorises: no geometric correlation
    H = nx.Graph()
    H.add_edges_from([e for e in _k5_minus_edge(0) + _k5_minus_edge(5)] + [(0, 5), (1, 6)])
    gs = sn.geometric_structure_from_graph(H, full=True)
    for (a, b), x in gs.items():
        if (a < 5) != (b < 5):
            assert max(x["shape_shape"]) < 1e-12 and x["volume_volume"] < 1e-12


def _tiles_state():
    """3x3 bound-entangled state from the Tiles UPB: PPT, detected by realignment."""
    e = np.eye(3)
    vec = lambda a, b: np.kron(a, b) / np.linalg.norm(np.kron(a, b))
    V = [vec(e[0], e[0] - e[1]), vec(e[0] - e[1], e[2]), vec(e[2], e[1] - e[2]),
         vec(e[1] - e[2], e[0]), vec(e.sum(0), e.sum(0))]
    return (np.eye(9) - sum(np.outer(v, v) for v in V)) / 4


def test_concurrence_lower_bound_known_states():
    bell = np.array([0, 1, -1, 0]) / np.sqrt(2)
    p = sn.concurrence_lower_bound_from_rho(np.outer(bell, bell), [0], return_parts=True)
    assert abs(p["bound"] - 1) < 1e-12 and abs(p["ppt_norm"] - 2) < 1e-12
    assert abs(p["realignment_norm"] - 2) < 1e-12
    assert sn.concurrence_lower_bound_from_rho(np.eye(4) / 4, [1]) == 0.0
    rng = np.random.default_rng(4)
    for _ in range(50):
        A = rng.normal(size=(4, rng.integers(1, 5))) + 1j * rng.normal(size=(4, 1))
        rho = A @ A.conj().T
        b = sn.concurrence_lower_bound_from_rho(rho, [0])
        assert b <= sn.concurrence_from_rho(rho) + 1e-12            # a lower bound
        # pure 1 + 2 qubits: bound <= exact I-concurrence
        v = rng.normal(size=8) + 1j * rng.normal(size=8)
        r8 = np.outer(v, v.conj())
        exact = sn.i_concurrence_from_rho(sn.reduce_rho(r8 / np.trace(r8).real, [0], n_sites=3))
        assert sn.concurrence_lower_bound_from_rho(r8, [0]) <= exact + 1e-12
        # positions reorder the qubits: A = {1} of 3 qubits equals dims on a permuted state
        t = (r8 / np.trace(r8).real).reshape((2,) * 6).transpose(1, 0, 2, 4, 3, 5).reshape(8, 8)
        assert abs(sn.concurrence_lower_bound_from_rho(r8, [1])
                   - sn.concurrence_lower_bound_from_rho(t, dims=(2, 4))) < 1e-12
    tiles = sn.concurrence_lower_bound_from_rho(_tiles_state(), dims=(3, 3), return_parts=True)
    assert abs(tiles["ppt_norm"] - 1) < 1e-12                       # PPT: invisible to E_N
    assert tiles["realignment_norm"] > 1.08 and tiles["bound"] > 0.05
    for bad in (dict(positions=[]), dict(positions=[0, 1]), dict()):
        try:
            sn.concurrence_lower_bound_from_rho(np.eye(4) / 4, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_i_concurrence_and_region_bound_on_graphs():
    G = nx.complete_graph(5)
    net = sn.flat_network(G)
    psi = sn.contract_state(net)
    assert abs(sn.i_concurrence(net, [0]) - 1) < 1e-12               # S(v) = 1 bit
    for A in ([0], [0, 1], [1, 3]):
        c = sn.i_concurrence(net, A)
        assert abs(c - sn.i_concurrence_from_state(psi, A)) < 1e-12
        rho = sn.rho_from_state(psi, A)
        purity = np.real(np.trace(rho @ rho)) / np.real(np.trace(rho)) ** 2
        assert abs(c - np.sqrt(2 * (1 - purity))) < 1e-12
        comp = [v for v in range(5) if v not in A]                      # same from either side
        assert abs(c - sn.i_concurrence_from_state(psi, comp)) < 1e-12
    W = nx.circulant_graph(12, [1, 5])
    regs = [[0, 6], [1, 7], [3, 9]]
    b, _ = sn.region_structure_from_graph(W, regs, quantity="concurrence_bound", entropies=False)
    b0, _ = sn.region_structure_from_graph(W, regs, quantity="concurrence_bound", entropies=False,
                                           dense_max_n=0)
    psiW = sn.contract_state(sn.flat_network(W))
    for (i, j), v in b.items():
        keep = sorted(regs[i] + regs[j])
        direct = sn.concurrence_lower_bound_from_rho(sn.rho_from_state(psiW, keep),
                                                     [keep.index(x) for x in regs[i]])
        assert abs(v - direct) < 1e-12 and abs(v - b0[(i, j)]) < 1e-10
    # E_N > 0 means ||rho^T_A|| > 1, so the bound must then be positive too
    en, _ = sn.region_structure_from_graph(W, regs, entropies=False)
    assert any(x > 1e-10 for x in en.values())
    for k in b:
        if en[k] > 1e-10:
            assert b[k] > 1e-10



# ---------------------------------------------------------------------------
# Holonomies on the network path
# ---------------------------------------------------------------------------

def _su2(rng):
    a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
    nrm = np.sqrt(abs(a) ** 2 + abs(b) ** 2)
    a, b = a / nrm, b / nrm
    return np.array([[a, -np.conj(b)], [b, np.conj(a)]])


def _state(net):
    return sn.get_state_tensor(net).ravel()


def _same_state(u, v, tol=1e-10):
    return abs(abs(np.vdot(u, v)) - 1) < tol


def _rx(t):
    """exp(-i t sigma_x)"""
    return np.array([[np.cos(t), -1j * np.sin(t)], [-1j * np.sin(t), np.cos(t)]])


def test_holonomy_network_conventions():
    rng = np.random.default_rng(11)
    G = nx.complete_graph(5)
    flat = _state(sn.flat_network(G))
    for hol in (None, {}, {e: np.eye(2) for e in G.edges()}):
        assert _same_state(_state(sn.holonomy_network(G, hol)), flat)
    assert "holonomy" not in sn.holonomy_network(G, {(0, 1): np.eye(2)}).tags

    # a key in the opposite orientation contributes the inverse
    hol = {e: _su2(rng) for e in G.edges()}
    rev = {(v, u): h.conj().T for (u, v), h in hol.items()}
    a = _state(sn.holonomy_network(G, hol))
    assert _same_state(a, _state(sn.holonomy_network(G, rev)))
    assert not _same_state(a, flat)

    for bad in ({(0, 7): np.eye(2)},                  # no such link
                {(0, 1): np.array([[1, 1], [0, 1]])},  # not unitary
                {(0, 1): np.eye(3)}):                  # wrong shape
        try:
            sn.holonomy_network(G, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")

    # parallel links need (u, v, key); a bare key is rejected
    M = _multigraph([(0, 1), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3),
                     (2, 3), (2, 4), (3, 4), (4, 4)])
    sn.check_four_valent(M)
    try:
        sn.holonomy_network(M, {(0, 1): _rx(0.3)})
    except ValueError:
        pass
    else:
        raise AssertionError("bare key accepted on parallel links")
    a = _state(sn.holonomy_network(M, {(0, 1, 1): _rx(0.3), (4, 4, 0): _rx(0.5)}))
    b = _state(sn.holonomy_network(M, {(1, 0, 1): _rx(-0.3), (4, 4, 0): _rx(0.5)}))
    assert _same_state(a, b)


def test_holonomy_gauge_invariance():
    rng = np.random.default_rng(12)
    for G in (nx.complete_graph(5), nx.circulant_graph(12, [1, 5])):
        edges = list(G.edges())
        hol = {e: _su2(rng) for e in edges}
        g = [_su2(rng) for _ in G]
        gauged = {(u, v): g[v] @ h @ g[u].conj().T for (u, v), h in hol.items()}
        a = _state(sn.holonomy_network(G, hol))
        b = _state(sn.holonomy_network(G, gauged))
        assert _same_state(a, b)
        # gauge fixing: the transformation that sets the holonomies of a
        # spanning tree to the identity leaves N+1 links with holonomies
        fixed = _tree_gauge_fixed(G, hol)
        assert len(fixed) == G.number_of_nodes() + 1
        assert _same_state(a, _state(sn.holonomy_network(G, fixed)))

    # a holonomy on a single link (identity elsewhere) multiplies the state by
    # tr(h)/2: the cut link carries a singlet. Simple, parallel and loop links.
    M = _multigraph([(0, 1), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3),
                     (2, 3), (2, 4), (3, 4), (4, 4)])
    for G, e in ((nx.complete_graph(5), (0, 1)), (M, (0, 1, 1)), (M, (4, 4, 0))):
        h = _su2(rng)
        a = sn.get_state_tensor(sn.holonomy_network(G, {e: h}), normalize=False)
        f = sn.get_state_tensor(sn.flat_network(G), normalize=False)
        assert np.allclose(a, np.trace(h) / 2 * f, atol=1e-14)
    G = nx.complete_graph(5)
    mi = sn.mutual_information_structure(
        sn.holonomy_network(G, {(0, 1): _su2(rng)}), G)
    assert all(abs(v - K5_EDGE_MI) < 1e-6 for v in mi.values())


def _tree_gauge_fixed(G, hol):
    """Holonomies after the gauge transformation that makes a spanning tree
    trivial; only the non-identity ones are returned."""
    h = {}
    for (u, v), m in hol.items():
        h[(u, v)], h[(v, u)] = m, m.conj().T       # v -> u carries the inverse
    g = {0: np.eye(2, dtype=complex)}
    for u, v in nx.bfs_edges(nx.minimum_spanning_tree(G), 0):
        g[v] = g[u] @ h[(u, v)].conj().T           # g_v h_{u->v} g_u^-1 = 1
    fixed = {(u, v): g[v] @ m @ g[u].conj().T for (u, v), m in hol.items()}
    return {e: m for e, m in fixed.items() if not np.allclose(m, np.eye(2))}


def test_holonomy_network_matches_circuit():
    try:
        import pennylane  # noqa: F401
    except ImportError:
        print("  (pennylane not installed -- holonomy circuit test skipped)")
        return
    rng = np.random.default_rng(13)
    G = nx.complete_graph(5)
    # given in edge-list orientation; the circuit orients links by its own
    # order and must apply the inverse where the two disagree
    hol = {e: _su2(rng) for e in G.edges()}
    pairs = list(itertools.combinations(range(5), 2))
    v = sn.circuit_state(G, holonomies=hol).reshape((2,) * 5)
    mi_c = _mi_from_vector(v, 5, pairs)
    mi_n = sn.mutual_information_structure(sn.holonomy_network(G, hol), G, full=True)
    for k in pairs:
        assert abs(mi_c[k] - mi_n[k]) < 1e-10, k
    # unknown keys are rejected by the circuit compiler too
    try:
        sn.build_circuit(G, holonomies={(0, 7): np.eye(2)})
    except ValueError:
        pass
    else:
        raise AssertionError("build_circuit accepted an unknown holonomy key")


def test_holonomy_network_matches_engine():
    try:
        import sympy  # noqa: F401
    except ImportError:
        print("  (sympy not installed -- engine holonomy test skipped)")
        return
    from sympy import I, Rational

    from spinnet.engine import Holonomy, SpinNetwork
    G = nx.complete_graph(5)
    edges = list(G.edges())
    j = Rational(1, 2)
    # complex SU(2) elements h = [[a, -b*], [b, a*]]
    params = [(Rational(3, 5), Rational(4, 5) * I), (Rational(5, 13), Rational(12, 13)),
              (Rational(3, 5) * I, Rational(4, 5))]
    ab = {e: params[i % 3] for i, e in enumerate(edges)}
    snet = SpinNetwork(edges, [j] * len(edges), [Holonomy(j, *ab[e]) for e in edges])
    psi = np.asarray(snet.state_vector(), dtype=complex).ravel()
    psi = psi / np.linalg.norm(psi)

    def mat(a, b):
        a, b = complex(a), complex(b)
        return np.array([[a, -np.conj(b)], [b, np.conj(a)]])
    net = sn.holonomy_network(G, {e: mat(*ab[e]) for e in edges})
    assert _same_state(psi, _state(net))


def test_vanishing_state_raises():
    # dipole: two nodes, four parallel links; i sigma_z on one link kills the
    # state (a vector operator between two spin-0 states)
    D = _multigraph([(0, 1)] * 4)
    hol = {(0, 1, 0): np.diag([1j, -1j])}
    net = sn.holonomy_network(D, hol)

    def raises(f):
        try:
            f()
        except ValueError as exc:
            assert "vanishes" in str(exc)
            return
        raise AssertionError("vanishing state not detected")
    raises(lambda: sn.contract_state(net))
    raises(lambda: sn.get_state_tensor(net))
    raises(lambda: sn.partial_trace(net, [0]))
    raises(lambda: sn.entropy(net, [0]))
    for dmax in (27, 0):                      # dense and network paths
        raises(lambda: sn.mutual_information_structure(net, D, dense_max_n=dmax))
        raises(lambda: sn.rdm_structure(net, D, dense_max_n=dmax))
    raises(lambda: sn.holonomy_network(D, hol, simplify=True))
    # a non-vanishing holonomy state of the same graph passes
    sn.mutual_information_structure(sn.holonomy_network(D, {(0, 1, 0): _rx(0.4)}), D)


def test_symmetric_warns_with_holonomies():
    import warnings
    G = nx.complete_graph(5)
    net = sn.holonomy_network(G, {e: _rx(0.7) for e in G.edges()})
    mi = sn.mutual_information_structure(net, G)
    cycle = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}
    for e, v in mi.items():
        assert abs(v - (0.2049007664 if e in cycle else 0.1218157451)) < 1e-9, e

    def warns(f):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            f()
        return any("symmetry reduction" in str(x.message) for x in w)
    assert warns(lambda: sn.mutual_information_structure_symmetric(net, G))
    assert warns(lambda: sn.concurrence_structure_symmetric(net, G))
    assert warns(lambda: sn.rdm_structure(net, G, symmetric=True))
    assert warns(lambda: sn.geometric_structure(net, G, symmetric=True))
    assert not warns(lambda: sn.mutual_information_structure(net, G))
    flat = sn.flat_network(G)
    assert not warns(lambda: sn.mutual_information_structure_symmetric(flat, G))
    assert not warns(lambda: sn.rdm_structure(flat, G, symmetric=True))



def _raises(exc, f, *args, **kwargs):
    try:
        f(*args, **kwargs)
    except exc:
        return True
    return False


def test_edges_to_pairs_rejects_overflow_and_bad_labels():
    # a fifth link end at node 0 used to spill silently into node 1's slots
    assert _raises(ValueError, sn.edges_to_pairs, [(0, 1)] * 5, N=2)
    assert _raises(ValueError, sn.edges_to_pairs, [(0, 0)] * 3, N=1)
    assert _raises(IndexError, sn.edges_to_pairs, [(0, 2)], N=2)
    assert _raises(IndexError, sn.edges_to_pairs, [(-1, 0)], N=2)
    assert _raises(ValueError, sn.edges_to_pairs, [(0, 1)], N=2)  # open slots: unsupported


def test_holonomy_given_twice_raises():
    G = nx.complete_graph(5)
    for bad in ({(0, 1): _rx(0.3), (1, 0): _rx(-0.3)},):
        try:
            sn.holonomy_network(G, bad)
        except ValueError as err:
            assert "more than once" in str(err), err
        else:
            raise AssertionError(f"accepted {bad}")
    M = _multigraph([(0, 1), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3),
                     (2, 3), (2, 4), (3, 4), (4, 4)])
    try:                                    # keyed and bare key for the single link 0-2
        sn.holonomy_network(M, {(0, 2, 0): _rx(0.3), (0, 2): _rx(0.3)})
    except ValueError as err:
        assert "more than once" in str(err), err
    else:
        raise AssertionError("keyed + bare key accepted")


def test_concurrence_bound_with_trivial_side_is_zero():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    for dims in ((1, 4), (4, 1)):
        assert sn.concurrence_lower_bound_from_rho(rho, dims=dims) == 0.0
        assert sn.concurrence_lower_bound_from_rho(rho, dims=dims, return_parts=True)["bound"] == 0.0


def test_i_concurrence_rejects_whole_network_and_bad_nodes():
    G = nx.complete_graph(5)
    net = sn.flat_network(G)
    psi = sn.contract_state(net)
    for A in (range(5), [0, 7], [-1]):
        assert _raises(ValueError, sn.i_concurrence, net, list(A)), A
        assert _raises(ValueError, sn.i_concurrence_from_state, psi, list(A)), A
    assert abs(sn.i_concurrence(net, [0, 1, 2, 3]) - sn.i_concurrence(net, [4])) < 1e-12


def test_viz_accepts_canonical_keys_and_empty_entropies():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = nx.Graph()
    G.add_nodes_from([4, 3, 2, 1, 0])
    G.add_edges_from(nx.complete_graph(5).edges())
    assert any(u > v for u, v in G.edges())          # edges() orientation != canonical
    canonical = sn.mi_from_rdms(sn.rdm_structure(sn.flat_network(G), G))
    assert all(a < b for a, b in canonical)
    plt.figure()
    sn.draw_pair_structure(G, canonical)
    assert _raises(KeyError, sn.draw_pair_structure, G, {})
    plt.close("all")

    K = nx.complete_graph(5)
    regs = [[0], [1, 2], [3]]
    en, S = sn.region_structure_from_graph(K, regs, entropies=False)
    assert S == {}
    plt.figure()
    sn.draw_region_structure(K, regs, en, S)                       # {} = no entropies
    sn.draw_region_structure(K, regs, {(j, i): v for (i, j), v in en.items()}, None)
    plt.close("all")

    import warnings
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = sn.mi_to_json(sn.mi_from_graph(K), N=5, gi=0, folder=d)
        assert path is not None and os.path.exists(path)


def test_engine_normalize_flag_and_complex_symbolic_norm():
    try:
        import sympy  # noqa: F401
    except ImportError:
        print("  (sympy not installed -- engine normalisation test skipped)")
        return
    from sympy import I, Rational

    from spinnet.engine import Holonomy, SpinNetwork
    j = Rational(1, 2)
    edges = [(0, 1)] * 4                                     # two nodes, four links
    hol = [Holonomy(j, Rational(3, 5), Rational(4, 5) * I),
           Holonomy(j, Rational(5, 13) * I, Rational(12, 13)),
           Holonomy(j, Rational(3, 5) * I, Rational(4, 5)),
           Holonomy(j, Rational(1), Rational(0))]
    snet = SpinNetwork(edges, [j] * 4, hol)
    raw = np.asarray(snet.state_vector(normalize=False), dtype=complex)
    unit = np.asarray(snet.state_vector(), dtype=complex)
    assert np.iscomplexobj(unit) and abs(np.linalg.norm(unit) - 1) < 1e-12
    assert abs(np.linalg.norm(raw) - 1) > 1e-3                # raw contraction, not normalised
    assert np.allclose(raw / np.linalg.norm(raw), unit, atol=1e-12)
    # the cache no longer pins the first call's normalisation
    assert np.allclose(snet.state_vector(normalize=False), raw, atol=1e-14)
    q = snet.state_quimb(normalize=False).to_dense(("k_0", "k_1"))
    assert np.allclose(q, raw, atol=1e-14)
    # symbolic state: unit norm with complex amplitudes (|R_i|^2, not R_i^2)
    R = np.array(snet.tensor_network_contracted_symbolic().tolist(), dtype=complex).ravel()
    assert abs(np.linalg.norm(R) - 1) < 1e-12
    assert _same_state(R, unit)


def test_rdm_checkpoint_rejects_other_state():
    G = nx.complete_graph(5)
    hol_a = {(0, 1): _rx(0.4)}
    hol_b = {(0, 1): _rx(0.9)}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "k5.npz")
        sn.rdm_structure(sn.flat_network(G), G, save_path=path)
        _, meta = sn.load_rdms(path)
        assert meta["state_fingerprint"] == "flat"
        assert _raises(ValueError, sn.rdm_structure,
                       sn.holonomy_network(G, hol_a), G, save_path=path)
        sn.rdm_structure(sn.flat_network(G), G, save_path=path)          # same state resumes

        path = os.path.join(d, "k5h.npz")
        first = sn.rdm_structure(sn.holonomy_network(G, hol_a), G, save_path=path)
        again = sn.rdm_structure(sn.holonomy_network(G, hol_a), G, save_path=path)
        assert all(np.allclose(first[k], again[k]) for k in first)
        assert _raises(ValueError, sn.rdm_structure,
                       sn.holonomy_network(G, hol_b), G, save_path=path)
        assert _raises(ValueError, sn.rdm_structure, sn.flat_network(G), G, save_path=path)

        # save_rdms on its own also records the state (via the returned dict,
        # or an explicit net), load -> save keeps it, and a resume checks it
        net_a = sn.holonomy_network(G, hol_a)
        rdms = sn.rdm_structure(net_a, G, full=True)
        fp = rdms.state_fingerprint
        assert fp.startswith("holonomy:")
        p1 = sn.save_rdms(os.path.join(d, "plain"), rdms, G=G)
        back, meta = sn.load_rdms(p1)
        assert meta["state_fingerprint"] == fp and back.state_fingerprint == fp
        p2 = sn.save_rdms(os.path.join(d, "again"), back, G=G)
        assert sn.load_rdms(p2)[1]["state_fingerprint"] == fp
        p3 = sn.save_rdms(os.path.join(d, "net"), dict(rdms), G=G, net=net_a)
        assert sn.load_rdms(p3)[1]["state_fingerprint"] == fp
        assert "state_fingerprint" not in sn.load_rdms(
            sn.save_rdms(os.path.join(d, "bare"), dict(rdms), G=G))[1]
        assert _raises(ValueError, sn.rdm_structure, sn.flat_network(G), G,
                       full=True, save_path=p1)


def test_named_graphs():
    import pynauty

    sizes = {"K5": 5, "octahedron": 6, "K44": 8, "T(3,3)": 9, "T(4,4)": 16, "T(5,5)": 25,
             "W(6,2)": 12, "W(8,2)": 16, "W(12,2)": 24, "Ci10(1,2)": 10, "Ci16(1,2)": 16,
             "graph_14_2": 14, "Folkman": 20}
    std = sn.standard_graphs()
    assert {k: G.number_of_nodes() for k, G in std.items()} == sizes
    for name, G in std.items():
        sn.check_four_valent(G)
        assert list(sn.named_graph(name).edges()) == list(G.edges()), name
    # fixed labellings: shared with the CPC test run input
    g6 = {"K5": "D~{", "octahedron": "E}lw", "graph_14_2": "M???FbgxFCBoF_F_?",
          "Folkman": "Ss`_GH_?G@K??@?@BW?ooE?oBW?EE??u?"}
    for name, s in g6.items():
        assert list(std[name].edges()) == list(nx.from_graph6_bytes(s.encode()).edges())
    # families and aliases
    assert list(sn.wreath(6).edges()) == list(nx.circulant_graph(12, [1, 5]).edges())
    assert nx.is_isomorphic(sn.named_graph("W(3,2)"), sn.octahedron())
    assert nx.is_isomorphic(sn.ring(5), sn.k5())
    for alias, ref in [("$K_{4,4}$", "K44"), ("K4,4", "K44"), ("K_5", "K5"), ("holt", "Doyle-Holt"),
                       ("(14,2)", "graph_14_2"), ("T_{4,4}", "T(4,4)"), ("T(4)", "T(4,4)"),
                       ("W8", "W(8,2)"), ("Ci_{10}(1,2)", "Ci10(1,2)")]:
        assert list(sn.named_graph(alias).edges()) == list(sn.named_graph(ref).edges()), alias
    assert sn.named_graph("T(3,4)").number_of_nodes() == 12
    for name in sn.graph_names():
        sn.check_four_valent(sn.named_graph(name))
    for bad, exc in [("W(2,2)", ValueError), ("T(2,5)", ValueError), ("Ci8(1,4)", ValueError),
                     ("Petersen", KeyError)]:
        try:
            sn.named_graph(bad)
        except exc:
            pass
        else:
            raise AssertionError(f"{bad} accepted")

    # Folkman: semisymmetric (edge- but not vertex-transitive), bipartite, |Aut| = 3840
    F = sn.folkman()
    assert nx.is_bipartite(F) and sn.is_edge_transitive(F) and not sn.is_vertex_transitive(F)

    def aut(G):
        g = pynauty.Graph(G.number_of_nodes(), adjacency_dict={v: list(G[v]) for v in G})
        return pynauty.autgrp(g)

    assert round(aut(F)[1]) == 3840
    # Doyle-Holt: half-transitive (vertex- and edge- but not arc-transitive), |Aut| = 54
    H = sn.doyle_holt()
    sn.check_four_valent(H)
    assert H.number_of_nodes() == 27 and nx.girth(H) == 5 and nx.diameter(H) == 3
    assert sn.is_vertex_transitive(H) and sn.is_edge_transitive(H)
    gens, order = aut(H)[:2]
    assert round(order) == 54
    arcs = list(H.edges()) + [(v, u) for u, v in H.edges()]
    orbit = {a: a for a in arcs}

    def find(a):
        while orbit[a] != a:
            a = orbit[a]
        return a

    for p in gens:
        for u, v in arcs:
            orbit[find((u, v))] = find((p[u], p[v]))
    assert len({find(a) for a in arcs}) == 2                  # not arc-transitive

    # physics through the named graphs
    assert abs(sn.mi_from_graph(sn.k5())[(0, 1)] - K5_EDGE_MI) < 1e-6
    assert max(sn.mi_from_graph_symmetric(sn.k44()).values()) < 1e-10
    D = sn.dipole()
    assert isinstance(D, nx.MultiGraph) and D.number_of_edges() == 4
    assert abs(sn.mi_from_graph(D)[(0, 1)] - 2.0) < 1e-10    # a Bell pair of intertwiner qubits



def test_disconnected_graphs():
    # The state of a graph with several components is the product of the
    # component states: no correlation across components, and every pipeline
    # handles it unchanged.
    K = nx.complete_graph(5)
    G = nx.disjoint_union(K, K)
    assert not nx.is_connected(G)
    sn.check_four_valent(G)
    full = sn.mi_from_graph(G, full=True)
    for (a, b), v in full.items():
        assert abs(v - (K5_EDGE_MI if (a < 5) == (b < 5) else 0.0)) < 1e-6, (a, b)
    for other in (sn.mi_from_graph_symmetric(G, full=True),
                  sn.mi_from_graph(G, full=True, dense_max_n=0)):
        assert max(abs(full[e] - v) for e, v in other.items()) < 1e-10
    net = sn.flat_network(G)
    assert abs(sn.entropy(net, list(range(5)))) < 1e-10              # a component is pure
    assert abs(sn.log_negativity(net, [0], [5])) < 1e-10
    assert abs(sn.log_negativity(net, [0], [1, 2]) - 0.391444606807) < 1e-10

    # non-isomorphic components, one of them a multigraph: K5 + dipole
    M = nx.disjoint_union(nx.MultiGraph(K), sn.graphs.dipole())
    sn.check_four_valent(M)
    fm = sn.mi_from_graph(M, full=True)
    assert abs(fm[(5, 6)] - 2) < 1e-10                              # the dipole: one Bell pair
    assert max(abs(v) for (a, b), v in fm.items() if (a < 5) != (b < 5)) < 1e-10
    assert max(abs(fm[e] - v) for e, v in sn.mi_from_graph_symmetric(M, full=True).items()) < 1e-10

    # holonomies: still a product; a vanishing component makes the state vanish
    h = {(0, 1): _rx(0.7), (5, 6): _rx(0.3)}
    hn = sn.holonomy_network(G, h)
    mh = sn.mutual_information_structure(hn, G, full=True)
    assert max(abs(v) for (a, b), v in mh.items() if (a < 5) != (b < 5)) < 1e-10
    zero_trace = np.array([[0, 1], [-1, 0]])                        # tr h = 0
    for dense_max_n in (27, 0):
        assert _raises(ValueError, sn.mutual_information_structure,
                       sn.holonomy_network(G, {(5, 6): zero_trace}), G,
                       dense_max_n=dense_max_n)

    try:
        import pennylane  # noqa: F401
    except ImportError:
        print("  (pennylane not installed -- disconnected circuit check skipped)")
        return
    mc = _mi_from_vector(sn.circuit_state(G, holonomies=h), 10, list(mh))
    assert max(abs(mh[e] - mc[e]) for e in mh) < 1e-10


def test_rho_from_state_node_order():
    """The node-ordered dense trace equals an explicit einsum, for a state with
    shuffled index order; an index other than k{i} (an open leg) raises."""
    import quimb.tensor as qtn
    rng = np.random.default_rng(7)
    inds = ['k3', 'k0', 'k10', 'k2', 'k1']                  # unsorted on purpose
    shape = (2, 2, 2, 2, 2)
    data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    psi = qtn.Tensor(data / np.linalg.norm(data), inds=inds)
    # Explicit reference: move the qubits to node order.
    order = ['k0', 'k1', 'k2', 'k3', 'k10']
    A = psi.transpose(*order).data
    letters = 'abcde'
    for keep in ([0], [10], [1, 3], [0, 2, 10], [3, 10]):
        pos = [[0, 1, 2, 3, 10].index(k) for k in keep]
        ket = ''.join(letters[i] if i not in pos else letters[i].upper() for i in range(5))
        bra = ''.join(letters[i] if i not in pos else 'VWXYZ'[i] for i in range(5))
        out = ''.join(letters[i].upper() for i in pos) + ''.join('VWXYZ'[i] for i in pos)
        ref = np.einsum(f'{ket},{bra}->{out}', A, A.conj()).reshape(2 ** len(keep), -1)
        assert np.allclose(sn.rho_from_state(psi, keep), ref, atol=1e-13)
    open_psi = qtn.Tensor(rng.normal(size=(2, 3, 2)), inds=['k0', 'm1_4', 'k1'])
    assert _raises(ValueError, sn.rho_from_state, open_psi, [0])


def test_open_networks_rejected():
    """Only closed networks are supported: every entry point that builds or
    traces a network rejects free links (unconnected slots)."""
    import quimb.tensor as qtn
    G = nx.complete_graph(5)
    G.remove_edge(0, 1)                                  # nodes 0, 1: one free leg each
    assert _raises(ValueError, sn.edges_to_pairs, G.edges(), N=5)
    assert _raises(ValueError, sn.flat_network, G)
    assert _raises(ValueError, sn.holonomy_network, G)
    pairs = [(0, 8), (1, 12), (2, 16), (4, 9), (5, 13), (6, 17), (10, 14), (11, 18), (15, 19)]
    assert _raises(ValueError, sn.get_network, [sn.singlet()] * 9, pairs, sn.get_iota(), N=5)
    # a hand-built network with an open leg is refused when traced
    iota = sn.get_iota()
    t = [qtn.Tensor(iota, inds=[f'k{i}'] + [f'm{i}_{s}' for s in range(1, 5)]) for i in range(2)]
    links = [qtn.Tensor(sn.singlet(), inds=[f'm0_{s}', f'm1_{s}']) for s in (1, 2, 3)]
    net = qtn.TensorNetwork(t + links)                   # m0_4, m1_4 left open
    assert _raises(ValueError, sn.partial_trace, net, [0])
    assert _raises(ValueError, sn.contract_state, net)
    assert _raises(ValueError, sn.get_state_tensor, net)
    assert _raises(ValueError, sn.mutual_information_structure, net, nx.Graph([(0, 1)]))
    assert _raises(ValueError, sn.build_circuit, G)
    try:
        from spinnet import engine
    except ImportError:
        print("  (sympy missing: SpinNetwork check skipped)")
        return
    from sympy import S
    E = list(G.edges())
    assert _raises(ValueError, engine.SpinNetwork, E, [S(1) / 2] * len(E),
                   [engine.Holonomy(S(1) / 2, 1, 0)] * len(E))


def test_auto_strategy():
    """dense_max_n="auto": the choice rule, path reuse, agreement with both
    strategies, and the plain/symmetric/RDM/geometry entry points."""
    import importlib
    E = importlib.import_module("spinnet.entropy")
    k5 = sn.k5()
    # N <= AUTO_DENSE_MIN_N: dense, no estimate; N > AUTO_DENSE_MAX_N: network.
    assert E._choose_dense(sn.flat_network(k5), 5, list(k5.edges()), None) == (True, {})
    w14 = sn.wreath(14)                                   # N = 28
    assert E._choose_dense(sn.flat_network(w14), 28, list(w14.edges()), None) == (False, {})
    # In between: low-treewidth W(11,2) goes to the network path (with a
    # reusable path per requested pair, none for a custom optimizer); the
    # torus T(5,5) to the dense one. Greedy trees are deterministic.
    G = sn.wreath(11)                                     # N = 22
    net = sn.flat_network(G)
    pairs = [tuple(sorted(e)) for e in G.edges()]
    dense, paths = E._choose_dense(net, 22, pairs, None)
    assert not dense and set(paths) == set(pairs)
    assert E._choose_dense(net, 22, pairs, 'greedy') == (False, {})
    assert E._choose_dense(net, 22, None, None) == (True, {})   # no subsets: old rule
    t55 = sn.torus(5, 5)
    assert E._choose_dense(sn.flat_network(t55), 25, list(t55.edges()), None)[0]
    # Early stopping gives the decision of the full sum: compare with it on
    # graphs where dense wins after a few pairs, after most, and where it loses.
    from spinnet.network import _doubled_network

    def full_sum_dense(g):
        nt, n = sn.flat_network(g), g.number_of_nodes()
        keys = [tuple(sorted(e)) for e in g.edges()]
        c = 0.0
        for k in keys:
            tn, row, col = _doubled_network(nt, list(k))
            c += float(tn.contraction_tree('greedy', output_inds=tuple(row + col)).contraction_cost())
        t_net = c / E.NET_COST_PER_S + len(keys) * E.NET_S_PER_RDM
        st = float(nt.contraction_tree('greedy', output_inds=nt.outer_inds()).contraction_cost())
        t_dense = st / E.NET_COST_PER_S + len(keys) * E.DENSE_S_PER_AMP * 2.0**n
        return t_dense <= t_net

    for g in (t55, G, *(nx.random_regular_graph(4, 22, seed=s) for s in (1, 2))):
        n = g.number_of_nodes()
        got = E._choose_dense(sn.flat_network(g), n, list(g.edges()), None)[0]
        assert got == full_sum_dense(g), (n, got)
    try:
        sn.mutual_information_structure(net, G, dense_max_n="fast")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown dense_max_n string must raise")
    # Same numbers whichever strategy runs.
    mi_auto = sn.mutual_information_structure(net, G)
    mi_net = sn.mutual_information_structure(net, G, dense_max_n=0)
    mi_dense = sn.mutual_information_structure(net, G, dense_max_n=10**9)
    assert max(abs(mi_auto[e] - mi_dense[e]) for e in mi_dense) < 1e-10
    assert max(abs(mi_net[e] - mi_dense[e]) for e in mi_dense) < 1e-10
    mi_sym = sn.mutual_information_structure_symmetric(net, G)
    assert max(abs(mi_sym[e] - mi_dense[e]) for e in mi_dense) < 1e-10
    conc = sn.concurrence_structure(net, G)
    conc_d = sn.concurrence_structure(net, G, dense_max_n=10**9)
    assert max(abs(conc[e] - conc_d[e]) for e in conc) < 1e-10
    rd = sn.rdm_structure(net, G)
    rd_d = sn.rdm_structure(net, G, dense_max_n=10**9)
    assert max(np.abs(rd[k] - rd_d[k]).max() for k in rd) < 1e-10
    ng = sn.node_geometry_structure(net, G)
    ng_d = sn.node_geometry_structure(net, G, dense_max_n=10**9)
    assert all(np.allclose(ng[v]["Q"], ng_d[v]["Q"], atol=1e-10) for v in ng)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} tests passed.")
