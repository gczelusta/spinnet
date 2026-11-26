"""
Pairwise entanglement of intertwiner qubits: the concurrence of two nodes.

Mutual information (spinnet_mi.entropy) measures the total correlation of two
nodes. For two qubits the concurrence (Wootters) decides whether that
correlation contains entanglement: C(rho_ab) = 0 if and only if the two-node
state is separable, C = 1 for a maximally entangled pair. This module mirrors
the MI API:

    concurrence_from_rho        <->  entropy_from_rho
    concurrence                 <->  mutual_info
    concurrence_structure       <->  mutual_information_structure
    concurrence_structure_symmetric  <->  mutual_information_structure_symmetric
    concurrence_from_graph      <->  mi_from_graph
    concurrence_from_graph_symmetric <->  mi_from_graph_symmetric
    concurrence_from_rdms       <->  mi_from_rdms

with the same options, the same pairs and keys (`network.adjacent_pairs`:
adjacent pairs once each, as G.edges() yields them, or all pairs with
`full=True`), multigraph support and contraction strategy (`entropy._rho_fn`:
dense state below `dense_max_n`, per-RDM network contraction above).

The concurrence is invariant under local unitaries (for u in U(2),
sigma_y u* sigma_y = det(u)* u), so the orbit reduction of the *_symmetric
functions -- one RDM per pair orbit of Aut(G), broadcast -- is exact, as it is
for entropies.

The general engine, `pair_structure`, evaluates any function of the two-node
density matrix over the probed pairs; with `symmetric=True` that function must
be invariant under local unitaries.

Entanglement between GROUPS of nodes: `log_negativity(net, A, B)` (and
`log_negativity_from_state`, `log_negativity_from_rho`) gives the logarithmic
negativity E_N = log2 || rho_AB^{T_A} ||_1 of the reduced state of A and B with
the rest traced out. Pairwise concurrence misses most of the entanglement of
these states, which is shared among many nodes; groups of neighbours are
typically entangled even when every pair is separable.
"""

from typing import Callable

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .entropy import _rho_fn
from .network import (adjacent_pairs, flat_network, get_path_optimizer, partial_trace,
                      rho_from_state)
from .rdms import orbit_map
from .symmetry import _autgrp, pair_orbit_reps

_YY = np.array([[0, 0, 0, -1],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [-1, 0, 0, 0]], dtype=float)      # sigma_y (x) sigma_y


def _canon(e: tuple[int, int]) -> tuple[int, int]:
    a, b = e
    return (a, b) if a <= b else (b, a)


def concurrence_from_rho(rho: np.ndarray) -> float:
    '''
    Wootters concurrence of a two-qubit density matrix.

    C = max(0, l1 - l2 - l3 - l4), with l_i, in decreasing order, the square
    roots of the eigenvalues of rho rho~, where
    rho~ = (sigma_y x sigma_y) rho* (sigma_y x sigma_y).

    Computed stably: with rho = A A^dagger (A = V sqrt(w) from the eigen-
    decomposition, round-off eigenvalues below 1e-13 of the largest set to
    zero), the l_i are the singular values of B = A^dagger (sigma_y x sigma_y) A*.
    No square root of a near-zero eigenvalue is taken, so pure and low-rank
    states are exact to round-off (for a pure state C = |<psi|sigma_y x
    sigma_y|psi*>|).

    Args:
        rho (np.ndarray): 4x4 density matrix of two qubits (row index
            2*i_a + i_b, as returned by partial_trace / rdm_structure); it may be
            un-normalised (trace = <Psi|Psi> on the network path) and is
            normalised here.
    Returns:
        float: concurrence in [0, 1]; 0 if and only if rho is separable.
    Raises:
        ValueError: if rho is not 4x4.
    '''
    rho = np.asarray(rho)
    if rho.shape != (4, 4):
        raise ValueError(f"concurrence needs a two-qubit (4x4) density matrix, got {rho.shape}")
    rho = (rho + rho.conj().T) / 2
    rho = rho / np.trace(rho).real
    w, v = np.linalg.eigh(rho)
    keep = w > 1e-13 * w.max()
    a = v[:, keep] * np.sqrt(w[keep])                  # rho = a a^dagger
    lam = np.linalg.svd(a.conj().T @ _YY @ a.conj(), compute_uv=False)
    lam = np.concatenate([lam, np.zeros(4 - len(lam))])
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def concurrence(net: qtn.TensorNetwork, a: int, b: int, optimize=None,
                ask_before_contract: bool = False, progbar: bool = False) -> float:
    '''
    Concurrence of nodes a and b, contracting their reduced density matrix
    directly from the network (no dense 2^N state). For many pairs of one state
    prefer concurrence_structure, which contracts the state once below the
    dense cutoff.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        a (int): first node.
        b (int): second node (distinct from a).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
    Returns:
        float: concurrence of the two-node state.
    '''
    if a == b:
        raise ValueError("concurrence needs two distinct nodes")
    if optimize is None:
        optimize = get_path_optimizer()
    rho = partial_trace(net, [a, b], optimize=optimize,
                        ask_before_contract=ask_before_contract, progbar=progbar)
    return concurrence_from_rho(rho)


def pair_structure(net: qtn.TensorNetwork, G: nx.Graph,
                   quantity: Callable[[np.ndarray], float], full: bool = False,
                   symmetric: bool = False, optimize=None, dense_max_n: int = 27,
                   ask_before_contract: bool = False, progbar: bool = False
                   ) -> dict[tuple[int, int], float]:
    '''
    Evaluate a function of the two-node density matrix on every probed pair.

    The pairs and keys are those of the MI functions: every pair of distinct
    adjacent nodes once, oriented as G.edges() first yields it, or every node
    pair with `full=True` (network.adjacent_pairs). Each pair's reduced density
    matrix is obtained with the strategy of entropy._rho_fn (dense state once
    below `dense_max_n`, per-RDM network contraction above), normalised to unit
    trace and ordered with the LOWER node label first, and passed to `quantity`.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): probed graph.
        quantity (callable): 4x4 unit-trace density matrix -> float.
        full (bool): all node pairs instead of adjacent pairs.
        symmetric (bool): contract one RDM per pair orbit of Aut(G) and
            broadcast its value. Exact only if `quantity` is invariant under
            local unitaries (entropies, MI, concurrence, negativity, spectra),
            because automorphism-related pairs have unitarily equivalent RDMs
            (symmetry.mutual_information_structure_symmetric); NOT valid for
            expectation values of fixed operators.
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int): contract the dense state once if N <= dense_max_n,
            otherwise one network contraction per pair RDM.
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
    Returns:
        dict[tuple[int, int], float]: pair -> quantity(rho_pair).
    '''
    N = G.number_of_nodes()
    probed = adjacent_pairs(G, full=full)
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)

    def value(pair):
        r = rho(list(pair))                      # rows ordered by sorted node index
        return float(quantity(r / np.trace(r).real))

    if not symmetric:
        return {e: value(_canon(e)) for e in probed}

    generators, _ = _autgrp(G)
    canon = [_canon(e) for e in probed]
    rep = pair_orbit_reps(canon, generators)
    computed: dict[tuple[int, int], float] = {}
    out = {}
    for e, c in zip(probed, canon):
        r = rep[c]
        if r not in computed:
            computed[r] = value(r)
        out[e] = computed[r]
    return out


def concurrence_structure(net: qtn.TensorNetwork, G: nx.Graph, full: bool = False,
                          optimize=None, dense_max_n: int = 27,
                          ask_before_contract: bool = False, progbar: bool = False
                          ) -> dict[tuple[int, int], float]:
    '''
    Concurrence of every adjacent pair of G (or of every node pair if
    full=True); same pairs and keys as entropy.mutual_information_structure.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): graph representing the probed structure.
        full (bool): if True, all node pairs; else every pair of distinct
            adjacent nodes, once (network.adjacent_pairs).
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int): contract the dense state once if N <= dense_max_n,
            otherwise one network contraction per pair RDM.
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
    Returns:
        dict[tuple[int, int], float]: pair -> concurrence.
    '''
    return pair_structure(net, G, concurrence_from_rho, full=full, symmetric=False,
                          optimize=optimize, dense_max_n=dense_max_n,
                          ask_before_contract=ask_before_contract, progbar=progbar)


def concurrence_structure_symmetric(net: qtn.TensorNetwork, G: nx.Graph,
                                    full: bool = False, optimize=None,
                                    dense_max_n: int = 27,
                                    ask_before_contract: bool = False,
                                    progbar: bool = False
                                    ) -> dict[tuple[int, int], float]:
    '''
    Symmetry-reduced concurrence_structure: identical result, but only one
    reduced density matrix per pair orbit of Aut(G) is contracted (exact: the
    concurrence is invariant under local unitaries). For a multigraph the
    automorphisms respect link multiplicities and self-loops (symmetry._autgrp).
    '''
    return pair_structure(net, G, concurrence_from_rho, full=full, symmetric=True,
                          optimize=optimize, dense_max_n=dense_max_n,
                          ask_before_contract=ask_before_contract, progbar=progbar)


def concurrence_from_graph(G: nx.Graph, full: bool = False, optimize=None,
                           dense_max_n: int = 27, ask_before_contract: bool = False,
                           progbar: bool = False, simplify: bool = False
                           ) -> dict[tuple[int, int], float]:
    '''
    Concurrence structure of the FLAT state (j=1/2, trivial holonomy) on G.
    Convenience wrapper: builds the network and calls concurrence_structure.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops are allowed.
        full (bool): all node pairs instead of adjacent pairs.
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int): contract the dense state once if N <= dense_max_n,
            otherwise one network contraction per pair RDM.
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
        simplify (bool): simplify the tensor network (network.flat_network).
    Returns:
        dict[tuple[int, int], float]: pair -> concurrence.
    '''
    net = flat_network(G, simplify=simplify)
    return concurrence_structure(net, G, full=full, optimize=optimize,
                                 dense_max_n=dense_max_n,
                                 ask_before_contract=ask_before_contract, progbar=progbar)


def concurrence_from_graph_symmetric(G: nx.Graph, full: bool = False, optimize=None,
                                     dense_max_n: int = 27,
                                     ask_before_contract: bool = False,
                                     progbar: bool = False, simplify: bool = False
                                     ) -> dict[tuple[int, int], float]:
    '''
    Symmetry-reduced counterpart of concurrence_from_graph: same result, one
    contraction per pair orbit of Aut(G).
    '''
    net = flat_network(G, simplify=simplify)
    return concurrence_structure_symmetric(net, G, full=full, optimize=optimize,
                                           dense_max_n=dense_max_n,
                                           ask_before_contract=ask_before_contract,
                                           progbar=progbar)


def concurrence_from_rdms(rdms: dict[tuple[int, ...], np.ndarray], G: nx.Graph = None,
                          full: bool = False) -> dict[tuple[int, int], float]:
    '''
    Concurrence of every pair present in `rdms` (as returned by
    rdms.rdm_structure / load_rdms), from the stored matrices alone -- no
    contraction.

    Pass `G` to expand a symmetry-reduced set (rdm_structure(symmetric=True),
    one RDM per orbit) to every adjacent pair of G -- or every node pair with
    `full=True` -- via rdms.orbit_map. Exact, because the concurrence is
    invariant under local unitaries. Keys are canonical (a, b) with a < b, as
    in rdms.mi_from_rdms.

    Args:
        rdms (dict): node tuple -> reduced density matrix.
        G (nx.Graph or nx.MultiGraph): graph the RDMs belong to (optional).
        full (bool): with G, cover all node pairs instead of adjacent pairs.
    Returns:
        dict[tuple[int, int], float]: pair -> concurrence.
    '''
    if G is None:
        return {k: concurrence_from_rho(v) for k, v in rdms.items() if len(k) == 2}
    om = orbit_map(G, rdms, full=full)
    out = {}
    for e in adjacent_pairs(G, full=full):
        key = _canon(e)
        if key in om:                       # orbit computed (a partial file may miss some)
            out[key] = concurrence_from_rho(rdms[om[key]])
    return out


# --------------------------------------------------------------------------
# entanglement between groups of nodes: logarithmic negativity
# --------------------------------------------------------------------------
def log_negativity_from_rho(rho: np.ndarray, positions: list[int],
                            n_sites: int = None) -> float:
    '''
    Logarithmic negativity E_N = log2 || rho^{T_X} ||_1 of a multi-qubit density
    matrix, with the partial transpose taken on the qubits at `positions`.

    E_N > 0 proves entanglement between the transposed qubits X and the others.
    For two qubits (and qubit-qutrit) E_N = 0 means separable; for larger groups
    it means only that no entanglement is detectable by the partial transpose
    (PPT entangled states exist). E_N is the same whichever side is transposed.
    For a pure bipartite state it equals the Renyi-1/2 entropy of either side.

    Args:
        rho (np.ndarray): density matrix of `n_sites` qubits, shape (2**n, 2**n),
            row/col ordered as in partial_trace / rho_from_state (sorted node
            index); it may be un-normalised and is normalised here.
        positions (list[int]): POSITIONS (0-based, in rho's own qubit order --
            not node labels) of the qubits to transpose.
        n_sites (int): number of qubits; inferred from the shape if None.
    Returns:
        float: logarithmic negativity in bits (ebits), >= 0.
    '''
    rho = np.asarray(rho)
    if n_sites is None:
        n_sites = int(round(np.log2(rho.shape[0])))
    if rho.shape != (2 ** n_sites, 2 ** n_sites):
        raise ValueError(f"expected a {2 ** n_sites}x{2 ** n_sites} matrix, got {rho.shape}")
    rho = rho / np.trace(rho).real
    t = rho.reshape((2,) * (2 * n_sites))
    perm = list(range(2 * n_sites))
    for i in positions:                       # swap row and column index of qubit i
        perm[i], perm[n_sites + i] = perm[n_sites + i], perm[i]
    pt = t.transpose(perm).reshape(2 ** n_sites, 2 ** n_sites)
    pt = (pt + pt.conj().T) / 2
    norm = float(np.abs(np.linalg.eigvalsh(pt)).sum())
    return max(0.0, float(np.log2(norm)))


def _groups(A, B) -> tuple[list[int], list[int]]:
    A, B = sorted(set(A)), sorted(set(B))
    if not A or not B:
        raise ValueError("both groups must be non-empty")
    if set(A) & set(B):
        raise ValueError(f"groups overlap: {sorted(set(A) & set(B))}")
    keep = sorted(A + B)
    return keep, [keep.index(a) for a in A]


def log_negativity(net: qtn.TensorNetwork, A: list[int], B: list[int], optimize=None,
                   ask_before_contract: bool = False, progbar: bool = False) -> float:
    '''
    Logarithmic negativity between the node groups A and B (disjoint; the rest
    of the network is traced out), contracting the reduced density matrix of
    A u B directly from the network (no dense 2^N state). The cost of the final
    step grows as 4^|A u B|; keep |A u B| <~ 12.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        A (list[int]): first group of nodes (non-empty).
        B (list[int]): second group of nodes (non-empty, disjoint from A).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
    Returns:
        float: E_N(A : B) in bits; see log_negativity_from_rho.
    '''
    keep, pos = _groups(A, B)
    if optimize is None:
        optimize = get_path_optimizer()
    rho = partial_trace(net, keep, optimize=optimize,
                        ask_before_contract=ask_before_contract, progbar=progbar)
    return log_negativity_from_rho(rho, pos, n_sites=len(keep))


def log_negativity_from_state(psi: qtn.Tensor, A: list[int], B: list[int]) -> float:
    '''
    Logarithmic negativity between the node groups A and B, traced from a
    pre-contracted dense state (network.contract_state); use this to evaluate
    many groups on one state when N is small enough for the dense state.

    Args:
        psi (qtn.Tensor): dense normalised state with open indices k0..k{N-1}.
        A (list[int]): first group of nodes (non-empty).
        B (list[int]): second group of nodes (non-empty, disjoint from A).
    Returns:
        float: E_N(A : B) in bits; see log_negativity_from_rho.
    '''
    keep, pos = _groups(A, B)
    return log_negativity_from_rho(rho_from_state(psi, keep), pos, n_sites=len(keep))
