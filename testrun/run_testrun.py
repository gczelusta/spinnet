"""
Comprehensive test run of spinnet-mi (the "sample input and output" of the CPC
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

import spinnet_mi as sm
from spinnet_mi.symmetry import _autgrp, pair_orbit_reps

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
    out(f"   vertex-transitive {sm.is_vertex_transitive(G)}, "
        f"edge-transitive {sm.is_edge_transitive(G)}; orbits: "
        f"nodes {len(set(node_orb))}, edges "
        f"{len(set(pair_orbit_reps(edges, gens).values()))}, pairs "
        f"{len(set(pair_orbit_reps(all_pairs, gens).values()))}")

    t0 = time.perf_counter()
    mi = sm.mi_from_graph(G)
    mi_sym = sm.mi_from_graph_symmetric(G)
    out(f"   edge MI [bits]   {summary(mi)}")
    out(f"   plain vs symmetric (edges)   {verdict(max_diff(mi, mi_sym))}")

    if N <= FULL_MAX_N:
        full = sm.mi_from_graph(G, full=True)
        full_sym = sm.mi_from_graph_symmetric(G, full=True)
        full_net = sm.mi_from_graph(G, full=True, dense_max_n=0)
        non_adj = {k: v for k, v in full.items() if not G.has_edge(*k)}
        out(f"   non-adjacent MI  {summary(non_adj)}")
        out(f"   plain vs symmetric (all pairs)   {verdict(max_diff(full, full_sym))}")
        out(f"   dense vs network path (all pairs)   {verdict(max_diff(full, full_net))}")
    print(f"   time {name}: {time.perf_counter() - t0:.2f} s", file=sys.stderr)


def run_rdms() -> None:
    out("== RDM persistence on W(6,2), all pairs")
    G = nx.circulant_graph(12, [1, 5])
    net = sm.flat_network(G)
    rdms = sm.rdm_structure(net, G, full=True)
    n1 = sum(len(k) == 1 for k in rdms)
    n2 = sum(len(k) == 2 for k in rdms)
    tr = max(abs(np.trace(r) - 1) for r in rdms.values())
    herm = max(np.abs(r - r.conj().T).max() for r in rdms.values())
    psd = min(np.linalg.eigvalsh(r).min() for r in rdms.values())
    out(f"   {n1} node RDMs (2x2), {n2} pair RDMs (4x4)")
    out(f"   unit trace {verdict(tr)}, hermitian {verdict(herm)}, "
        f"PSD {'PASS' if psd > -TOL else 'FAIL'}")

    with tempfile.TemporaryDirectory() as d:
        path = sm.save_rdms(os.path.join(d, "w62.npz"), rdms, G=G)
        back, meta = sm.load_rdms(path)
    rt = max(np.abs(back[k] - rdms[k]).max() for k in rdms)
    out(f"   save/load round trip {verdict(rt)}; metadata graph6 "
        f"{meta['graph6']}, complete={meta.get('complete', True)}")

    mi_direct = sm.mi_from_graph(G, full=True)
    mi_saved = sm.mi_from_rdms(back)
    out(f"   MI from stored RDMs vs contraction {verdict(max_diff(mi_direct, mi_saved))}")

    sz = np.diag([1.0, -1.0])
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    out(f"   <Z_0> = {clean(sm.expect(back[(0,)], sz)):.6f}, "
        f"<Z_0 Z_1> = {clean(sm.expect(back[(0, 1)], np.kron(sz, sz))):.6f}, "
        f"<X_0 X_1> = {clean(sm.expect(back[(0, 1)], np.kron(sx, sx))):.6f}")

    red = sm.rdm_structure(net, G, full=True, symmetric=True)
    expanded = sm.mi_from_rdms(red, G=G, full=True)
    out(f"   symmetric RDM set: {len(red)} matrices "
        f"(keys {sorted(k for k in red if len(k) == 2)[:4]} ...)")
    out(f"   orbit-expanded MI vs plain {verdict(max_diff(mi_direct, expanded))}")


def run_circuits() -> None:
    out("== Quantum-circuit compiler on K5")
    G = nx.complete_graph(5)
    order = sm.min_width_order(G)
    m = sm.metrics(G, order)
    out(f"   min-width order: blocks {m['blocks']}, qubits {m['qubits']}, "
        f"projections {m['projections']}, 2-qubit gates {m['two_qubit_gates']}")
    try:
        import pennylane  # noqa: F401
    except ImportError:
        out("   PennyLane not installed -- circuit simulation SKIPPED")
        return
    spec = sm.build_circuit(G, order=order)
    _, p = sm.projected_state(spec)
    psi = sm.circuit_state(G, order=order)
    # MI of the circuit state, through the same dense-state RDM routine.
    import quimb.tensor as qtn
    t = qtn.Tensor(psi, inds=[f"k{i}" for i in range(5)])
    ent = {k: sm.entropy_from_state(t, list(k)) for k in
           [(v,) for v in range(5)] + [tuple(e) for e in G.edges()]}
    mi_c = {e: ent[(e[0],)] + ent[(e[1],)] - ent[e] for e in G.edges()}
    out(f"   postselection probability p = {p:.6f}")
    out(f"   circuit MI vs tensor-network MI {verdict(max_diff(mi_c, sm.mi_from_graph(G)))}")


def run_engine() -> None:
    out("== Symbolic engine: Wigner 4j intertwiner, j1=j2=j3=j4=1/2")
    try:
        from sympy import Rational

        from spinnet_mi.engine import Wigner4j
    except ImportError:
        out("   sympy not installed -- SKIPPED")
        return
    w = Wigner4j(*[Rational(1, 2)] * 4)
    iota_e = np.asarray(w.tensor_numeric(), dtype=float)
    gram = iota_e.reshape(iota_e.shape[0], -1) @ iota_e.reshape(iota_e.shape[0], -1).T
    out(f"   allowed k: {[str(k) for k in w.list_k]}; orthonormal {verdict(np.abs(gram - np.eye(2)).max())}")
    G = nx.complete_graph(5)
    pairs = sm.edges_to_pairs(G.edges())
    net = sm.get_network([sm.singlet()] * len(pairs), pairs, iota_e, N=5)
    mi_e = sm.mutual_information_structure(net, G)
    out(f"   K5 edge MI with the engine's iota vs bundled iota "
        f"{verdict(max_diff(mi_e, sm.mi_from_graph(G)))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", default=os.path.join(HERE, "input", "test_graphs.txt"))
    ap.add_argument("--check", action="store_true",
                    help="compare the report with testrun/expected_output.txt")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out(f"spinnet-mi {sm.__version__} test run")
    for name, G in load_graphs(args.input):
        run_graph(name, G)
    run_rdms()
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
