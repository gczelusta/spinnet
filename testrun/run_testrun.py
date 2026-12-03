"""
Comprehensive test run of spinnet (the "sample input and output" of the CPC
Program Library submission).

Input : testrun/input/test_graphs.txt  (one `name graph6` per line)
Output: a deterministic report on stdout; testrun/expected_output.txt is the
        reference produced on the author's machine.

    python testrun/run_testrun.py                 # print the report
    python testrun/run_testrun.py --check         # also compare with the reference

What it exercises, per input graph:
  * nauty symmetry data: vertex/edge transitivity, node/edge/pair orbit counts;
  * the edge MI structure by the plain scan AND by the symmetry-reduced scan,
    and their maximal difference (an independent check of automorphism
    covariance, see the paper);
  * for N <= 12 the full (all-pairs) MI structure, again by both pipelines,
    and the dense-once path against the per-RDM network path (dense_max_n=0);
and globally:
  * RDM persistence: rdm_structure -> save_rdms -> load_rdms -> mi_from_rdms,
    expectation values, and the orbit-reduced RDM set expanded with orbit_map;
  * the geometry of the quantum tetrahedra: closure and the spectrum of the
    oriented volume, node expectations and pair invariants of K5 against their
    exact values (1/3; 2/7, 2/7, 1/7), a slot-specific dihedral covariance, and
    on W(6,2) plain vs symmetric and independence of the edge order;
  * the quantum-circuit compiler on K5 (needs the `circuits` extra);
  * the symbolic engine's Wigner 4j intertwiner (needs the `engine` extra).

Numbers are printed rounded (MI to 1e-6 bits) and agreement checks as PASS/FAIL
against a 1e-10 tolerance, so the report is identical across machines and BLAS
builds. Wall times go to stderr and are not part of the reference.
"""

import argparse
import difflib
import os
import sys
import tempfile
import time

import networkx as nx
import numpy as np

import spinnet as sn
from spinnet.symmetry import _autgrp, pair_orbit_reps

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-10
FULL_MAX_N = 12

_lines: list[str] = []


def out(s: str = "") -> None:
    _lines.append(s)
    print(s, flush=True)


def clean(x: float) -> float:
    """Round to 1e-6 and remove the sign of a numerical zero."""
    r = round(float(x), 6)
    return 0.0 if r == 0 else r


def verdict(err: float) -> str:
    return f"{'PASS' if err < TOL else 'FAIL'} (< {TOL:.0e})"


def max_diff(a: dict, b: dict) -> float:
    assert set(a) == set(b), "pipelines returned different keys"
    return max(abs(a[k] - b[k]) for k in a)


def summary(mi: dict) -> str:
    if not mi:
        return "(none)"
    v = np.array(list(mi.values()))
    return (f"min {clean(v.min()):.6f}  max {clean(v.max()):.6f}  "
            f"mean {clean(v.mean()):.6f}  distinct(1e-6) "
            f"{len({clean(x) for x in v})}")


def load_graphs(path: str) -> list[tuple[str, nx.Graph]]:
    graphs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, g6 = line.split()
            graphs.append((name, nx.from_graph6_bytes(g6.encode())))
    return graphs


def run_graph(name: str, G: nx.Graph) -> None:
    N, E = G.number_of_nodes(), G.number_of_edges()
    out(f"== {name}: N={N}, |E|={E}, 4-regular={all(d == 4 for _, d in G.degree())}")

    gens, node_orb = _autgrp(G)
    edges = sorted(tuple(sorted(e)) for e in G.edges())
    all_pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
    out(f"   vertex-transitive {sn.is_vertex_transitive(G)}, "
        f"edge-transitive {sn.is_edge_transitive(G)}; orbits: "
        f"nodes {len(set(node_orb))}, edges "
        f"{len(set(pair_orbit_reps(edges, gens).values()))}, pairs "
        f"{len(set(pair_orbit_reps(all_pairs, gens).values()))}")

    t0 = time.perf_counter()
    mi = sn.mi_from_graph(G)
    mi_sym = sn.mi_from_graph_symmetric(G)
    out(f"   edge MI [bits]   {summary(mi)}")
    out(f"   plain vs symmetric (edges)   {verdict(max_diff(mi, mi_sym))}")

    if N <= FULL_MAX_N:
        full = sn.mi_from_graph(G, full=True)
        full_sym = sn.mi_from_graph_symmetric(G, full=True)
        full_net = sn.mi_from_graph(G, full=True, dense_max_n=0)
        non_adj = {k: v for k, v in full.items() if not G.has_edge(*k)}
        out(f"   non-adjacent MI  {summary(non_adj)}")
        out(f"   plain vs symmetric (all pairs)   {verdict(max_diff(full, full_sym))}")
        out(f"   dense vs network path (all pairs)   {verdict(max_diff(full, full_net))}")
    print(f"   time {name}: {time.perf_counter() - t0:.2f} s", file=sys.stderr)


def run_rdms() -> None:
    out("== RDM persistence on W(6,2), all pairs")
    G = nx.circulant_graph(12, [1, 5])
    net = sn.flat_network(G)
    rdms = sn.rdm_structure(net, G, full=True)
    n1 = sum(len(k) == 1 for k in rdms)
    n2 = sum(len(k) == 2 for k in rdms)
    tr = max(abs(np.trace(r) - 1) for r in rdms.values())
    herm = max(np.abs(r - r.conj().T).max() for r in rdms.values())
    psd = min(np.linalg.eigvalsh(r).min() for r in rdms.values())
    out(f"   {n1} node RDMs (2x2), {n2} pair RDMs (4x4)")
    out(f"   unit trace {verdict(tr)}, hermitian {verdict(herm)}, "
        f"PSD {'PASS' if psd > -TOL else 'FAIL'}")

    with tempfile.TemporaryDirectory() as d:
        path = sn.save_rdms(os.path.join(d, "w62.npz"), rdms, G=G)
        back, meta = sn.load_rdms(path)
    rt = max(np.abs(back[k] - rdms[k]).max() for k in rdms)
    out(f"   save/load round trip {verdict(rt)}; metadata graph6 "
        f"{meta['graph6']}, complete={meta.get('complete', True)}")

    mi_direct = sn.mi_from_graph(G, full=True)
    mi_saved = sn.mi_from_rdms(back)
    out(f"   MI from stored RDMs vs contraction {verdict(max_diff(mi_direct, mi_saved))}")

    sz = np.diag([1.0, -1.0])
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    out(f"   <Z_0> = {clean(sn.expect(back[(0,)], sz)):.6f}, "
        f"<Z_0 Z_1> = {clean(sn.expect(back[(0, 1)], np.kron(sz, sz))):.6f}, "
        f"<X_0 X_1> = {clean(sn.expect(back[(0, 1)], np.kron(sx, sx))):.6f}")

    red = sn.rdm_structure(net, G, full=True, symmetric=True)
    expanded = sn.mi_from_rdms(red, G=G, full=True)
    out(f"   symmetric RDM set: {len(red)} matrices "
        f"(keys {sorted(k for k in red if len(k) == 2)[:4]} ...)")
    out(f"   orbit-expanded MI vs plain {verdict(max_diff(mi_direct, expanded))}")


def geo_diff(a: dict, b: dict) -> float:
    """Largest difference between two geometric structures (dicts of invariants)."""
    assert set(a) == set(b), "pipelines returned different keys"
    return max(max(np.abs(np.subtract(a[k]["shape_shape"], b[k]["shape_shape"])).max(),
                   abs(a[k]["volume_volume"] - b[k]["volume_volume"]),
                   abs(a[k]["mixed"] - b[k]["mixed"])) for k in a)


def run_geometry() -> None:
    out("== Geometry of the quantum tetrahedra (j=1/2)")
    closure = sum(sn.dot_operator(0, b) for b in (1, 2, 3))
    q_eig = np.linalg.eigvalsh(sn.oriented_volume_operator((0, 1, 2)))
    out(f"   closure J_0.(J_1+J_2+J_3) = -3/4 {verdict(np.abs(closure + 0.75 * np.eye(2)).max())}; "
        f"spectrum of Q = +-sqrt(3)/4 {verdict(np.abs(q_eig - np.array([-1, 1]) * np.sqrt(3) / 4).max())}")

    G = nx.complete_graph(5)
    net = sn.flat_network(G)
    node = sn.node_geometry_structure(net, G)[0]
    cos = list(node["cos_dihedral"].values())
    out(f"   K5 node 0: <cos theta_ab> min {clean(min(cos)):.6f} max {clean(max(cos)):.6f}, "
        f"<Q> {clean(node['Q']):.6f}, spread of Q {clean(node['Q_spread']):.6f}, "
        f"<V> {clean(node['V']):.6f}")
    out(f"   K5 node 0 vs regular tetrahedron (1/3) {verdict(max(abs(c - 1 / 3) for c in cos))}")

    geo = sn.geometric_structure_from_graph(G)
    v = geo[next(iter(geo))]
    exact = {k: {"shape_shape": [2 / 7, 2 / 7], "volume_volume": 1 / 7, "mixed": 0.0} for k in geo}
    out(f"   K5 edge invariants: shape-shape {clean(v['shape_shape'][0]):.6f}, "
        f"{clean(v['shape_shape'][1]):.6f}; orientation {clean(v['volume_volume']):.6f}; "
        f"mixed {clean(v['mixed']):.6f}")
    out(f"   K5 all edges vs exact (2/7, 2/7, 1/7, 0) {verdict(geo_diff(geo, exact))}")
    dc = sn.dihedral_correlation(net, G, 0, ((0, 1), (0, 2)), 1, ((1, 0), (1, 2)))
    out(f"   K5 cov(cos theta at node 0 [links 01,02], at node 1 [links 10,12]) "
        f"= {clean(dc):.6f}; vs 8/63 {verdict(abs(dc - 8 / 63))}")

    W = nx.circulant_graph(12, [1, 5])
    full = sn.geometric_structure_from_graph(W, full=True)
    full_sym = sn.geometric_structure_from_graph(W, full=True, symmetric=True)
    lead = [x["shape_shape"][0] for x in full.values()]
    out(f"   W(6,2) leading shape-shape value over all pairs: min {clean(min(lead)):.6f} "
        f"max {clean(max(lead)):.6f} distinct(1e-6) {len({clean(x) for x in lead})}")
    out(f"   W(6,2) plain vs symmetric (all pairs)   {verdict(geo_diff(full, full_sym))}")
    rng = np.random.default_rng(7)
    edges = list(W.edges())
    H = nx.Graph()
    H.add_nodes_from(range(W.number_of_nodes()))
    H.add_edges_from([edges[i][::rng.choice([1, -1])] for i in rng.permutation(len(edges))])
    out(f"   W(6,2) shuffled edge order and orientation   "
        f"{verdict(geo_diff(full, sn.geometric_structure_from_graph(H, full=True)))}")


def run_circuits() -> None:
    out("== Quantum-circuit compiler on K5")
    G = nx.complete_graph(5)
    order = sn.min_width_order(G)
    m = sn.metrics(G, order)
    out(f"   min-width order: blocks {m['blocks']}, qubits {m['qubits']}, "
        f"projections {m['projections']}, 2-qubit gates {m['two_qubit_gates']}")
    try:
        import pennylane  # noqa: F401
    except ImportError:
        out("   PennyLane not installed -- circuit simulation SKIPPED")
        return
    spec = sn.build_circuit(G, order=order)
    _, p = sn.projected_state(spec)
    psi = sn.circuit_state(G, order=order)
    # MI of the circuit state, through the same dense-state RDM routine.
    import quimb.tensor as qtn
    t = qtn.Tensor(psi, inds=[f"k{i}" for i in range(5)])
    ent = {k: sn.entropy_from_state(t, list(k)) for k in
           [(v,) for v in range(5)] + [tuple(e) for e in G.edges()]}
    mi_c = {e: ent[(e[0],)] + ent[(e[1],)] - ent[e] for e in G.edges()}
    out(f"   postselection probability p = {p:.6f}")
    out(f"   circuit MI vs tensor-network MI {verdict(max_diff(mi_c, sn.mi_from_graph(G)))}")


def run_engine() -> None:
    out("== Symbolic engine: Wigner 4j intertwiner, j1=j2=j3=j4=1/2")
    try:
        from sympy import Rational

        from spinnet.engine import Wigner4j
    except ImportError:
        out("   sympy not installed -- SKIPPED")
        return
    w = Wigner4j(*[Rational(1, 2)] * 4)
    iota_e = np.asarray(w.tensor_numeric(), dtype=float)
    gram = iota_e.reshape(iota_e.shape[0], -1) @ iota_e.reshape(iota_e.shape[0], -1).T
    out(f"   allowed k: {[str(k) for k in w.list_k]}; orthonormal {verdict(np.abs(gram - np.eye(2)).max())}")
    G = nx.complete_graph(5)
    pairs = sn.edges_to_pairs(G.edges())
    net = sn.get_network([sn.singlet()] * len(pairs), pairs, iota_e, N=5)
    mi_e = sn.mutual_information_structure(net, G)
    out(f"   K5 edge MI with the engine's iota vs bundled iota "
        f"{verdict(max_diff(mi_e, sn.mi_from_graph(G)))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", default=os.path.join(HERE, "input", "test_graphs.txt"))
    ap.add_argument("--check", action="store_true",
                    help="compare the report with testrun/expected_output.txt")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out(f"spinnet {sn.__version__} test run")
    for name, G in load_graphs(args.input):
        run_graph(name, G)
    run_rdms()
    run_geometry()
    run_circuits()
    run_engine()
    print(f"total time: {time.perf_counter() - t0:.1f} s", file=sys.stderr)

    n_fail = sum(line.count("FAIL") for line in _lines)
    out(f"== {n_fail} failed checks")
    if args.check:
        with open(os.path.join(HERE, "expected_output.txt")) as fh:
            ref = fh.read().splitlines()
        # The version line may legitimately differ between releases.
        diff = list(difflib.unified_diff(ref[1:], _lines[1:], "expected", "this run",
                                         lineterm=""))
        print("\n".join(diff) if diff else "report identical to expected_output.txt",
              file=sys.stderr)
        return 1 if diff or n_fail else 0
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
