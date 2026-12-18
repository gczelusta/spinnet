r"""
Pairwise entanglement of intertwiner qubits: the concurrence of two nodes.

Mutual information (spinnet.entropy) measures the total correlation of two
nodes. For two qubits the concurrence (Wootters) decides whether that
correlation contains entanglement: $C(\rho_{ab}) = 0$ if and only if the two-node
state is separable, $C = 1$ for a maximally entangled pair. This module mirrors
the MI API:

    concurrence_from_rho        <->  entropy_from_rho
    concurrence                 <->  mutual_info
    concurrence_structure       <->  mutual_information_structure
    concurrence_structure_symmetric  <->  mutual_information_structure_symmetric
    concurrence_from_graph      <->  mi_from_graph
    concurrence_from_graph_symmetric <->  mi_from_graph_symmetric
    concurrence_from_rdms       <->  mi_from_rdms

with the same options, the same pairs and keys (`network.adjacent_pairs`:
adjacent pairs once each, as `G.edges()` yields them, or all pairs with
`full=True`), multigraph support and contraction strategy (`entropy._rho_fn`:
dense state or per-RDM network contraction, chosen by `dense_max_n`).

The concurrence is invariant under local unitaries (for $u \in U(2)$,
$\sigma_y u^* \sigma_y = \det(u)^* u$), so the orbit reduction of the `*_symmetric`
functions -- one RDM per pair orbit of $\mathrm{Aut}(G)$, broadcast -- is exact, as it is
for entropies.

The general engine, `pair_structure`, evaluates any function of the two-node
density matrix over the probed pairs; with `symmetric=True` that function must
be invariant under local unitaries.

Entanglement between GROUPS of nodes: `log_negativity(net, A, B)` (and
`log_negativity_from_state`, `log_negativity_from_rho`) gives the logarithmic
negativity $E_N = \log_2 \lVert\rho_{AB}^{T_A}\rVert_1$ of the reduced state of A and B with
the rest traced out. Pairwise concurrence misses most of the entanglement of
these states, which is shared among many nodes; groups of neighbours are
typically entangled even when every pair is separable.

Concurrence beyond two qubits: for mixed states of larger subsystems the
concurrence (a convex roof) has no closed form. `concurrence_lower_bound_from_rho`
gives the computable lower bound of Chen, Albeverio and Fei from the partial
transpose and the realignment of $\rho_{AB}$ (the latter also detects some states
with a positive partial transpose), and `i_concurrence*` the exact value for a
pure bipartition (a node set against the rest of the network).

Entanglement between REGIONS: `region_structure(net, G, regions)` evaluates
the log negativity (or the MI, or any function of the two-region density
matrix) between every pair of regions of a partition-like list of node sets,
plus the entropy of each region; `viz.draw_region_structure` draws the result
as a graph of regions.
"""

from typing import Callable

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .entropy import _rho_fn, entropy_from_rho
from .network import (adjacent_pairs, flat_network, get_path_optimizer, partial_trace,
                      reduce_rho, rho_from_state)
from .rdms import orbit_map
from .symmetry import _autgrp, _warn_if_holonomies, pair_orbit_reps

_YY = np.array([[0, 0, 0, -1],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [-1, 0, 0, 0]], dtype=float)      # sigma_y (x) sigma_y


def _canon(e: tuple[int, int]) -> tuple[int, int]:
    r"""
    Canonical (sorted) form of a node pair.

    Args:
        e (tuple[int, int]): node pair in any orientation.

    Returns:
        tuple[int, int]: `(a, b)` with $a \le b$.
    """
    a, b = e
    return (a, b) if a <= b else (b, a)


def concurrence_from_rho(rho: np.ndarray) -> float:
    r'''
    Wootters concurrence of a two-qubit density matrix.

    $$
    C = \max(0, \lambda_1 - \lambda_2 - \lambda_3 - \lambda_4),
    $$

    with $\lambda_i$, in decreasing order, the square roots of the eigenvalues
    of $\rho\tilde\rho$, where
    $\tilde\rho = (\sigma_y \otimes \sigma_y)\, \rho^* (\sigma_y \otimes \sigma_y)$.

    Computed stably: with $\rho = A A^\dagger$ ($A = V \sqrt{w}$ from the eigen-
    decomposition, round-off eigenvalues below $10^{-13}$ of the largest set to
    zero), the $\lambda_i$ are the singular values of
    $B = A^\dagger (\sigma_y \otimes \sigma_y) A^*$.
    No square root of a near-zero eigenvalue is taken, so pure and low-rank
    states are exact to round-off (for a pure state
    $C = |\langle\psi|\sigma_y \otimes \sigma_y|\psi^*\rangle|$).

    Args:
        rho (np.ndarray): $4\times 4$ density matrix of two qubits (row index
            $2 i_a + i_b$, as returned by `partial_trace` / `rdm_structure`); it may be
            un-normalised (trace $= \langle\Psi|\Psi\rangle$ on the network path) and is
            normalised here.

    Returns:
        float: concurrence in $[0, 1]$; 0 if and only if $\rho$ is separable.

    Raises:
        ValueError: if rho is not $4\times 4$.

    Caveats:
        - Do not replace this by square roots of the eigenvalues of $\rho\tilde\rho$:
          that loses about 8 digits for pure and low-rank states.
        - Two qubits only; for larger subsystems use
          `concurrence_lower_bound_from_rho` or `i_concurrence_from_rho`.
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
    r'''
    Concurrence of nodes a and b, contracting their reduced density matrix
    directly from the network (no dense $2^N$ state). For many pairs of one state
    prefer `concurrence_structure`, which contracts the state once when that
    is cheaper (see `entropy._rho_fn`).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see `network.partial_trace`).
        a (int): first node.
        b (int): second node (distinct from a).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).

    Returns:
        float: concurrence in $[0, 1]$ of the two-node state (symmetric in a, b).

    Raises:
        ValueError: if `a == b`, or if `net` carries holonomies and its state
            vanishes (network.partial_trace).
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
                   symmetric: bool = False, optimize=None, dense_max_n: int | str = "auto",
                   ask_before_contract: bool = False, progbar: bool = False
                   ) -> dict[tuple[int, int], float]:
    r'''
    Evaluate a function of the two-node density matrix on every probed pair.

    The pairs and keys are those of the MI functions: every pair of distinct
    adjacent nodes once, oriented as `G.edges()` first yields it, or every node
    pair with `full=True` (`network.adjacent_pairs`). Each pair's reduced density
    matrix is obtained with the strategy of `entropy._rho_fn` (dense state once
    or per-RDM network contraction, chosen by `dense_max_n`), normalised to unit
    trace and ordered with the LOWER node label first, and passed to `quantity`.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see `network.partial_trace`).
        G (nx.Graph or nx.MultiGraph): probed graph.
        quantity (callable): $4\times 4$ unit-trace density matrix -> float (or any
            value, e.g. a dict, which is returned as is).
        full (bool): all node pairs instead of adjacent pairs (default False).
        symmetric (bool): contract one RDM per pair orbit of $\mathrm{Aut}(G)$ and
            broadcast its value (default False). Valid for the flat state; warns for a
            network with holonomies (use symmetric=False for it). Automorphism-related pairs have RDMs related
            by local unitaries, namely the permutations of leg slots induced
            on each node qubit (symmetry.mutual_information_structure_symmetric).
            Exact if `quantity` is invariant under those: any local-unitary
            invariant (entropies, MI, concurrence, negativity, spectra), and
            the leg-order-independent invariants of geometry.py; NOT valid
            for expectation values of fixed operators.
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).

    Returns:
        dict[tuple[int, int], float]: pair -> `quantity(rho_pair)`, keyed by the
            pairs exactly as network.adjacent_pairs yields them (G.edges()
            orientation, not sorted); scalar values are cast to float, others
            returned unchanged.

    Raises:
        ValueError: if `net` carries holonomies and its state vanishes
            (network.contract_state / partial_trace).

    Caveats:
        - The RDM passed to `quantity` always has the lower node label first,
          even when the key is oriented (b, a) with b > a.
        - symmetric=True is wrong for quantities that are not invariant under
          the leg-relabelling local unitaries, and in general with holonomies
          (only a UserWarning is issued).
        - On the dense path the full $2^N$ state is held in memory ("auto"
          allows it up to $N = 27$: 1 GiB, 2 GiB complex); pass a smaller
          integer `dense_max_n` on small machines.
    '''
    N = G.number_of_nodes()
    probed = adjacent_pairs(G, full=full)
    canon = [_canon(e) for e in probed]
    if symmetric:
        _warn_if_holonomies(net)
        generators, _ = _autgrp(G)
        rep = pair_orbit_reps(canon, generators)
        subsets = sorted(set(rep.values()))
    else:
        subsets = canon
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar,
                  subsets=subsets)

    def value(pair):
        r = rho(list(pair))                      # rows ordered by sorted node index
        q = quantity(r / np.trace(r).real)
        return float(q) if np.ndim(q) == 0 and not isinstance(q, dict) else q

    if not symmetric:
        return {e: value(c) for e, c in zip(probed, canon)}

    computed: dict[tuple[int, int], float] = {}
    out = {}
    for e, c in zip(probed, canon):
        r = rep[c]
        if r not in computed:
            computed[r] = value(r)
        out[e] = computed[r]
    return out


def concurrence_structure(net: qtn.TensorNetwork, G: nx.Graph, full: bool = False,
                          optimize=None, dense_max_n: int | str = "auto",
                          ask_before_contract: bool = False, progbar: bool = False
                          ) -> dict[tuple[int, int], float]:
    r'''
    Concurrence of every adjacent pair of G (or of every node pair if
    full=True); same pairs and keys as entropy.mutual_information_structure.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see `network.partial_trace`).
        G (nx.Graph or nx.MultiGraph): graph representing the probed structure.
        full (bool): if True, all node pairs; else every pair of distinct
            adjacent nodes, once (network.adjacent_pairs). Default False.
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).

    Returns:
        dict[tuple[int, int], float]: pair -> concurrence in $[0, 1]$, keyed by
            the pairs as network.adjacent_pairs yields them (G.edges() orientation).

    Raises:
        ValueError: if `net` carries holonomies and its state vanishes.
    '''
    return pair_structure(net, G, concurrence_from_rho, full=full, symmetric=False,
                          optimize=optimize, dense_max_n=dense_max_n,
                          ask_before_contract=ask_before_contract, progbar=progbar)


def concurrence_structure_symmetric(net: qtn.TensorNetwork, G: nx.Graph,
                                    full: bool = False, optimize=None,
                                    dense_max_n: int | str = "auto",
                                    ask_before_contract: bool = False,
                                    progbar: bool = False
                                    ) -> dict[tuple[int, int], float]:
    r'''
    Symmetry-reduced concurrence_structure: identical result, but only one
    reduced density matrix per pair orbit of $\mathrm{Aut}(G)$ is contracted (exact: the
    concurrence is invariant under local unitaries). For a multigraph the
    automorphisms respect link multiplicities and self-loops (symmetry._autgrp).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see `network.partial_trace`).
        G (nx.Graph or nx.MultiGraph): graph representing the probed structure.
        full (bool): if True, all node pairs; else every pair of distinct
            adjacent nodes, once (network.adjacent_pairs). Default False.
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).

    Returns:
        dict[tuple[int, int], float]: pair -> concurrence in $[0, 1]$, same keys
            as concurrence_structure (G.edges() orientation).

    Raises:
        ValueError: if `net` carries holonomies and its state vanishes.

    Caveats:
        - Valid for the flat state only: with holonomies (even a uniform one)
          the result is wrong in general; a UserWarning is issued.
        - On the dense path the state is contracted anyway, so the orbit
          reduction then saves only traces, not contractions ("auto" accounts
          for this: with few orbits it favours the network path).
    '''
    return pair_structure(net, G, concurrence_from_rho, full=full, symmetric=True,
                          optimize=optimize, dense_max_n=dense_max_n,
                          ask_before_contract=ask_before_contract, progbar=progbar)


def concurrence_from_graph(G: nx.Graph, full: bool = False, optimize=None,
                           dense_max_n: int | str = "auto", ask_before_contract: bool = False,
                           progbar: bool = False, simplify: bool = False
                           ) -> dict[tuple[int, int], float]:
    '''
    Concurrence structure of the FLAT state ($j=1/2$, trivial holonomy) on G.
    Convenience wrapper: builds the network and calls `concurrence_structure`.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops are allowed.
        full (bool): all node pairs instead of adjacent pairs (default False).
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).
        simplify (bool): simplify the tensor network (network.flat_network;
            default False).

    Returns:
        dict[tuple[int, int], float]: pair -> concurrence in $[0, 1]$, keyed by
            the pairs as network.adjacent_pairs yields them (G.edges() orientation).

    Raises:
        ValueError: if G is not 4-valent or its nodes are not labelled 0..N-1
            (network.check_four_valent).
    '''
    net = flat_network(G, simplify=simplify)
    return concurrence_structure(net, G, full=full, optimize=optimize,
                                 dense_max_n=dense_max_n,
                                 ask_before_contract=ask_before_contract, progbar=progbar)


def concurrence_from_graph_symmetric(G: nx.Graph, full: bool = False, optimize=None,
                                     dense_max_n: int | str = "auto",
                                     ask_before_contract: bool = False,
                                     progbar: bool = False, simplify: bool = False
                                     ) -> dict[tuple[int, int], float]:
    r'''
    Symmetry-reduced counterpart of concurrence_from_graph: same result, one
    contraction per pair orbit of $\mathrm{Aut}(G)$.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops are allowed.
        full (bool): all node pairs instead of adjacent pairs (default False).
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).
        simplify (bool): simplify the tensor network (network.flat_network;
            default False).

    Returns:
        dict[tuple[int, int], float]: pair -> concurrence in $[0, 1]$, same keys
            as concurrence_from_graph (G.edges() orientation).

    Raises:
        ValueError: if G is not 4-valent or its nodes are not labelled 0..N-1
            (network.check_four_valent).
    '''
    net = flat_network(G, simplify=simplify)
    return concurrence_structure_symmetric(net, G, full=full, optimize=optimize,
                                           dense_max_n=dense_max_n,
                                           ask_before_contract=ask_before_contract,
                                           progbar=progbar)


def concurrence_from_rdms(rdms: dict[tuple[int, ...], np.ndarray], G: nx.Graph = None,
                          full: bool = False) -> dict[tuple[int, int], float]:
    r'''
    Concurrence of every pair present in `rdms` (as returned by
    `rdms.rdm_structure` / `load_rdms`), from the stored matrices alone -- no
    contraction.

    Pass `G` to expand a symmetry-reduced set (`rdm_structure(symmetric=True)`,
    one RDM per orbit) to every adjacent pair of G -- or every node pair with
    `full=True` -- via `rdms.orbit_map`. Exact, because the concurrence is
    invariant under local unitaries. Keys are canonical `(a, b)` with $a < b$, as
    in `rdms.mi_from_rdms`.

    Args:
        rdms (dict[tuple[int, ...], np.ndarray]): node tuple -> reduced density
            matrix; only the $4\times 4$ pair entries (2-tuples) are used.
        G (nx.Graph or nx.MultiGraph): graph the RDMs belong to (optional,
            default None).
        full (bool): with G, cover all node pairs instead of adjacent pairs
            (default False; ignored without G).

    Returns:
        dict[tuple[int, int], float]: pair -> concurrence in $[0, 1]$. Without G,
            one entry per pair key of `rdms` (keys as stored); with G, canonical
            sorted keys `(a, b)`, $a < b$, in `network.adjacent_pairs` order.

    Raises:
        ValueError: if a stored pair matrix is not $4\times 4$ (`concurrence_from_rho`).

    Caveats:
        - Without G a symmetry-reduced set yields the orbit representatives
          only; pass G to expand it.
        - With G, pairs whose orbit has no stored representative (partial
          checkpoint) are silently omitted.
        - Keys differ from concurrence_structure (canonical, not G.edges()
          orientation).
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
    r'''
    Logarithmic negativity $E_N = \log_2 \lVert\rho^{T_X}\rVert_1$ of a multi-qubit density
    matrix, with the partial transpose taken on the qubits at `positions`.

    $E_N > 0$ proves entanglement between the transposed qubits $X$ and the others.
    For two qubits (and qubit-qutrit) $E_N = 0$ means separable; for larger groups
    it means only that no entanglement is detectable by the partial transpose
    (PPT entangled states exist). $E_N$ is the same whichever side is transposed.
    For a pure bipartite state it equals the Renyi-1/2 entropy of either side.

    Args:
        rho (np.ndarray): density matrix of `n_sites` qubits, shape `(2**n, 2**n)`,
            row/col ordered as in `partial_trace` / `rho_from_state` (sorted node
            index); it may be un-normalised and is normalised here.
        positions (list[int]): POSITIONS (0-based, in rho's own qubit order --
            not node labels) of the qubits to transpose.
        n_sites (int): number of qubits; inferred from the shape if None
            (default).

    Returns:
        float: logarithmic negativity in bits (ebits), $\ge 0$.

    Raises:
        ValueError: if rho is not `(2**n_sites, 2**n_sites)`.

    Caveats:
        - $E_N = 0$ is conclusive (separable) only for $2\times 2$ and $2\times 3$ systems;
          for larger groups PPT-entangled states give 0.
        - `positions` is not validated: an empty list gives 0, and positions
          are not node labels.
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
    r"""
    Validate two node groups and locate A within their union.

    Args:
        A (iterable[int]): first group of nodes (duplicates are dropped).
        B (iterable[int]): second group of nodes (duplicates are dropped).

    Returns:
        tuple[list[int], list[int]]: `(keep, pos)` with `keep` the sorted $A\cup B$,
            the nodes of the joint RDM in row order, and pos the positions of the
            nodes of A within keep.

    Raises:
        ValueError: if a group is empty or the groups overlap.
    """
    A, B = sorted(set(A)), sorted(set(B))
    if not A or not B:
        raise ValueError("both groups must be non-empty")
    if set(A) & set(B):
        raise ValueError(f"groups overlap: {sorted(set(A) & set(B))}")
    keep = sorted(A + B)
    return keep, [keep.index(a) for a in A]


def log_negativity(net: qtn.TensorNetwork, A: list[int], B: list[int], optimize=None,
                   ask_before_contract: bool = False, progbar: bool = False) -> float:
    r'''
    Logarithmic negativity between the node groups A and B (disjoint; the rest
    of the network is traced out), contracting the reduced density matrix of
    $A\cup B$ directly from the network (no dense $2^N$ state). The reduced density
    matrix has $4^{|A\cup B|}$ entries and its eigendecomposition costs
    $O(8^{|A\cup B|})$; keep $|A\cup B| \lesssim 12$.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see `network.partial_trace`).
        A (list[int]): first group of nodes (non-empty).
        B (list[int]): second group of nodes (non-empty, disjoint from A).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).

    Returns:
        float: $E_N(A : B)$ in bits, $\ge 0$; see `log_negativity_from_rho`.

    Raises:
        ValueError: if A or B is empty, if they overlap, or if `net` carries
            holonomies and its state vanishes.

    Caveats:
        - $E_N = 0$ proves separability only for $2\times 2$ and $2\times 3$ systems, i.e. here
          only for $|A| = |B| = 1$.
        - No size cap is enforced (unlike `region_structure`'s `max_sites`).
    '''
    keep, pos = _groups(A, B)
    if optimize is None:
        optimize = get_path_optimizer()
    rho = partial_trace(net, keep, optimize=optimize,
                        ask_before_contract=ask_before_contract, progbar=progbar)
    return log_negativity_from_rho(rho, pos, n_sites=len(keep))


def log_negativity_from_state(psi: qtn.Tensor, A: list[int], B: list[int]) -> float:
    r'''
    Logarithmic negativity between the node groups A and B, traced from a
    pre-contracted dense state (`network.contract_state`); use this to evaluate
    many groups on one state when N is small enough for the dense state.

    Args:
        psi (qtn.Tensor): dense normalised state with open indices `k0..k{N-1}`.
        A (list[int]): first group of nodes (non-empty).
        B (list[int]): second group of nodes (non-empty, disjoint from A).

    Returns:
        float: $E_N(A : B)$ in bits, $\ge 0$; see `log_negativity_from_rho`.

    Raises:
        ValueError: if A or B is empty or if they overlap.

    Caveats:
        - $E_N = 0$ proves separability only for $2\times 2$ and $2\times 3$ systems, i.e. here
          only for $|A| = |B| = 1$.
    '''
    keep, pos = _groups(A, B)
    return log_negativity_from_rho(rho_from_state(psi, keep), pos, n_sites=len(keep))


# --------------------------------------------------------------------------
# concurrence of two subsystems
# --------------------------------------------------------------------------
def _bipartite(rho, positions, n_sites, dims):
    r"""
    rho as a `(dA, dB, dA, dB)` array with A = qubits at `positions` (or `dims=(dA, dB)`).

    Args:
        rho (np.ndarray): density matrix; normalised to unit trace here.
        positions (list[int] or None): qubit positions (in rho's own order) of
            subsystem A; B is the rest. Ignored if `dims` is given.
        n_sites (int or None): number of qubits; inferred from the shape if
            None. Ignored if `dims` is given.
        dims (tuple[int, int] or None): `(dA, dB)` if rho is already ordered as
            $A \otimes B$.

    Returns:
        np.ndarray: normalised rho with axes $(i_A, i_B, j_A, j_B)$, where A's
            qubits keep their relative order.

    Raises:
        ValueError: if the shape does not match `dims` or `2**n_sites`, if
            neither `positions` nor `dims` is given, or if `positions` is not a
            proper non-empty subset of `0..n_sites-1`.
    """
    rho = np.asarray(rho)
    rho = rho / np.trace(rho).real
    if dims is not None:
        dA, dB = dims
        if rho.shape != (dA * dB, dA * dB):
            raise ValueError(f"rho has shape {rho.shape}, expected {(dA * dB,) * 2}")
        return rho.reshape(dA, dB, dA, dB)
    if positions is None:
        raise ValueError("give the qubit positions of subsystem A, or dims=(dA, dB)")
    if n_sites is None:
        n_sites = int(round(np.log2(rho.shape[0])))
    if rho.shape != (2 ** n_sites, 2 ** n_sites):
        raise ValueError(f"expected a {2 ** n_sites}x{2 ** n_sites} matrix, got {rho.shape}")
    A = sorted(set(positions))
    if not A or len(A) == n_sites or not set(A) <= set(range(n_sites)):
        raise ValueError(f"positions must be a proper non-empty subset of 0..{n_sites - 1}")
    B = [i for i in range(n_sites) if i not in A]
    t = rho.reshape((2,) * (2 * n_sites))
    order = A + B
    t = t.transpose(order + [n_sites + i for i in order])
    return t.reshape(2 ** len(A), 2 ** len(B), 2 ** len(A), 2 ** len(B))


def concurrence_lower_bound_from_rho(rho: np.ndarray, positions: list[int] = None,
                                     n_sites: int = None, dims: tuple[int, int] = None,
                                     return_parts: bool = False):
    r'''
    Lower bound on the concurrence of a bipartite state $\rho_{AB}$ of any
    dimensions (Chen, Albeverio, Fei, Phys. Rev. Lett. 95, 040504 (2005)):

    $$
    C(\rho) \ge \sqrt{\frac{2}{m (m - 1)}}\,
    \left(\max\left(\lVert\rho^{T_A}\rVert_1, \lVert R(\rho)\rVert_1\right) - 1\right),
    $$

    $m = \min(\dim A, \dim B)$, with the concurrence normalised as
    $C(\psi) = \sqrt{2 (1 - \mathrm{Tr}\,\rho_A^2)}$ for pure states (1 for a two-qubit Bell
    pair, where the bound is tight). The first norm is the partial-transpose
    (PPT / negativity) test; the second is the realignment (computable cross
    norm) test, $R_{(i k),(j l)} = \rho_{(i j),(k l)}$, which also detects some
    entangled states with a positive partial transpose. A positive bound proves
    entanglement; a zero bound proves nothing.

    For mixed states beyond two qubits the concurrence itself (a convex roof)
    has no closed form; for two qubits use `concurrence_from_rho` (exact), for a
    pure bipartition `i_concurrence_from_state`.

    Args:
        rho (np.ndarray): density matrix (normalised here).
        positions (list[int]): qubit positions (in rho's own order) of
            subsystem A; B is the rest. For a state of qubits ordered as in
            `partial_trace` / `rho_from_state`. Default None (then `dims` is
            required).
        n_sites (int): number of qubits; inferred if None (default).
        dims (tuple[int, int]): instead of positions, rho is already ordered
            as $A \otimes B$ with these dimensions (any $d$, not only qubits); takes
            precedence over `positions` and `n_sites`. Default None.
        return_parts (bool): also return the two norms (default False).

    Returns:
        float or dict: the bound ($\ge 0$) or, with `return_parts=True`, a dict
            `{"bound": float, "ppt_norm": float, "realignment_norm": float}`
            holding the bound, $\lVert\rho^{T_A}\rVert_1$ and
            $\lVert R(\rho)\rVert_1$.

    Raises:
        ValueError: if the shape of rho does not match `dims` or `2**n_sites`,
            if neither `positions` nor `dims` is given, or if `positions` is
            not a proper non-empty subset of `0..n_sites-1`.

    Caveats:
        - Only a lower bound: zero proves nothing, and for two qubits it is
          never above the exact Wootters value (`concurrence_from_rho`).
        - With $\min(d_A, d_B) = 1$ there is no entanglement and the bound is 0
          (the formula's prefactor is undefined there).
    '''
    t = _bipartite(rho, positions, n_sites, dims)
    dA, dB = t.shape[0], t.shape[1]
    pt = t.transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)        # transpose on A
    pt = (pt + pt.conj().T) / 2
    ppt = float(np.abs(np.linalg.eigvalsh(pt)).sum())
    R = t.transpose(0, 2, 1, 3).reshape(dA * dA, dB * dB)
    real = float(np.linalg.svd(R, compute_uv=False).sum())
    m = min(dA, dB)
    # A side of dimension 1 carries no entanglement (every state is a product
    # with it); the formula's prefactor would divide by zero there.
    bound = (0.0 if m < 2 else
             max(0.0, np.sqrt(2.0 / (m * (m - 1))) * (max(ppt, real) - 1.0)))
    if return_parts:
        return {"bound": float(bound), "ppt_norm": ppt, "realignment_norm": real}
    return float(bound)


def i_concurrence_from_rho(rho_A: np.ndarray) -> float:
    r'''
    Concurrence of a PURE bipartite state from the reduced density matrix of
    one side (Rungta et al., Phys. Rev. A 64, 042315 (2001)):
    $C = \sqrt{2 (1 - \mathrm{Tr}\,\rho_A^2)}$; 1 for a two-qubit Bell pair, 0 for a product.
    Only meaningful if the global state of A and its complement is pure.

    Args:
        rho_A (np.ndarray): reduced density matrix of one side of the pure
            bipartition, any dimension $d$; may be un-normalised (normalised
            here).

    Returns:
        float: concurrence in $[0, \sqrt{2 (1 - 1/d)}]$.

    Caveats:
        - For a mixed global state this is not the concurrence (it then
          measures the mixedness of $\rho_A$); use
          `concurrence_lower_bound_from_rho` or `concurrence_from_rho` instead.
    '''
    rho_A = np.asarray(rho_A) / np.trace(rho_A).real
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - np.real(np.trace(rho_A @ rho_A))))))


def _proper_subset(A, n_nodes: int) -> list[int]:
    '''
    Validate the node set A of a bipartition A : rest of an `n_nodes` network.

    Args:
        A (iterable[int]): node set (duplicates are dropped).
        n_nodes (int): number of nodes N of the network.

    Returns:
        list[int]: `sorted(set(A))`.

    Raises:
        ValueError: if A is empty, has a node outside `0..N-1`, or is the whole
            network (no rest to be entangled with).
    '''
    A = sorted(set(A))
    if not A:
        raise ValueError("A must be non-empty")
    bad = [v for v in A if not 0 <= v < n_nodes]
    if bad:
        raise ValueError(f"nodes {bad} are outside 0..{n_nodes - 1}")
    if len(A) == n_nodes:
        raise ValueError("A is the whole network: the bipartition A : rest "
                         "needs a non-empty rest")
    return A


def _n_nodes(inds) -> int:
    '''
    Number of nodes of a state, counted from its open qubit indices `k0`, `k1`, ...

    Args:
        inds (iterable[str]): open (outer) index names.

    Returns:
        int: the number of indices named `k<digits>`.
    '''
    return sum(1 for ix in inds if ix[:1] == 'k' and ix[1:].isdigit())


def i_concurrence_from_state(psi: qtn.Tensor, A: list[int]) -> float:
    r'''
    Concurrence between the node set A and the rest of the network (pure
    state), traced from a pre-contracted dense state (`network.contract_state`).

    Args:
        psi (qtn.Tensor): dense state with open indices `k0..k{N-1}`, as
            returned by `network.contract_state`.
        A (list[int]): node set (non-empty, a proper subset of the nodes;
            duplicates are dropped).

    Returns:
        float: concurrence $\sqrt{2 (1 - \mathrm{Tr}\,\rho_A^2)}$ of the bipartition
            A : rest, in $[0, \sqrt{2 (1 - 2^{-|A|})}]$.

    Raises:
        ValueError: if A is empty, has a node outside the network, or is the
            whole network.

    Caveats:
        - $\rho_A$ is a dense $2^{|A|}\times 2^{|A|}$ matrix; pass the smaller side (the
          value is the same for A and its complement).
    '''
    A = _proper_subset(A, _n_nodes(psi.inds))
    return i_concurrence_from_rho(rho_from_state(psi, A))


def i_concurrence(net: qtn.TensorNetwork, A: list[int], optimize=None,
                  ask_before_contract: bool = False, progbar: bool = False) -> float:
    r'''
    Concurrence between the node set A and the rest of the network (pure
    state), contracting the reduced density matrix of A from the network
    ($2^{|A|}\times 2^{|A|}$; keep $|A| \lesssim 12$, or pass the smaller side).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see `network.partial_trace`).
        A (list[int]): node set (non-empty, a proper subset of the nodes;
            duplicates are dropped).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).

    Returns:
        float: concurrence $\sqrt{2 (1 - \mathrm{Tr}\,\rho_A^2)}$ of the bipartition
            A : rest, in $[0, \sqrt{2 (1 - 2^{-|A|})}]$.

    Raises:
        ValueError: if A is empty, has a node outside the network or is the
            whole network, or if `net` carries holonomies and its state
            vanishes.

    Caveats:
        - No size cap: $\rho_A$ is a dense $2^{|A|}\times 2^{|A|}$ matrix; pass the
          smaller side (the value is the same for A and its complement).
    '''
    A = _proper_subset(A, _n_nodes(net.outer_inds()))
    if optimize is None:
        optimize = get_path_optimizer()
    return i_concurrence_from_rho(partial_trace(net, A, optimize=optimize,
                                                ask_before_contract=ask_before_contract,
                                                progbar=progbar))


def _mi_from_rho(rho: np.ndarray, pos_a: list[int], pos_b: list[int]) -> float:
    """
    Mutual information $I(a : b)$ of a joint multi-qubit density matrix.

    Args:
        rho (np.ndarray): density matrix of `n = len(pos_a) + len(pos_b)` qubits,
            shape `(2**n, 2**n)`; may be un-normalised.
        pos_a (list[int]): positions (in rho's own qubit order) of part a.
        pos_b (list[int]): positions of part b.

    Returns:
        float: $S(a) + S(b) - S(ab)$ in bits.

    Caveats:
        - `pos_a` and `pos_b` must together cover all positions of rho: $S(ab)$ is
          the entropy of the whole of rho.
    """
    n = len(pos_a) + len(pos_b)
    return (entropy_from_rho(reduce_rho(rho, pos_a, n_sites=n))
            + entropy_from_rho(reduce_rho(rho, pos_b, n_sites=n)) - entropy_from_rho(rho))


def _negativity_quantity(rho: np.ndarray, pos_a: list[int], pos_b: list[int]) -> float:
    """
    Region quantity `"log_negativity"`: $E_N(a : b)$ of a joint density matrix.

    Args:
        rho (np.ndarray): density matrix of `len(pos_a) + len(pos_b)` qubits.
        pos_a (list[int]): positions of part a (the transposed side).
        pos_b (list[int]): positions of part b (only its length is used).

    Returns:
        float: logarithmic negativity in bits (`log_negativity_from_rho`).
    """
    return log_negativity_from_rho(rho, pos_a, n_sites=len(pos_a) + len(pos_b))


def _concurrence_bound_quantity(rho: np.ndarray, pos_a: list[int], pos_b: list[int]) -> float:
    r"""
    Region quantity `"concurrence_bound"`: Chen-Albeverio-Fei lower bound on the
    concurrence of parts a and b of a joint density matrix.

    Args:
        rho (np.ndarray): density matrix of `len(pos_a) + len(pos_b)` qubits.
        pos_a (list[int]): positions of part a.
        pos_b (list[int]): positions of part b (only its length is used).

    Returns:
        float: lower bound $\ge 0$ (`concurrence_lower_bound_from_rho`).
    """
    return concurrence_lower_bound_from_rho(rho, pos_a, n_sites=len(pos_a) + len(pos_b))


_REGION_QUANTITIES = {"log_negativity": _negativity_quantity, "mi": _mi_from_rho,
                      "concurrence_bound": _concurrence_bound_quantity}


def _check_regions(regions, N: int) -> list[list[int]]:
    """
    Validate a list of regions.

    Args:
        regions (list[iterable[int]]): node sets (duplicates are dropped).
        N (int): number of nodes of the graph.

    Returns:
        list[list[int]]: each region as a sorted list of distinct nodes, in
            the input order.

    Raises:
        ValueError: if a region is empty, has nodes outside `0..N-1`, or
            overlaps an earlier region.
    """
    regions =[sorted(set(R)) for R in regions]
    seen = set()
    for i, R in enumerate(regions):
        if not R:
            raise ValueError(f"region {i} is empty")
        if not set(R) <= set(range(N)):
            raise ValueError(f"region {i} has nodes outside 0..{N - 1}: {R}")
        if seen & set(R):
            raise ValueError(f"region {i} overlaps an earlier region: {sorted(seen & set(R))}")
        seen |= set(R)
    return regions


def region_structure(net: qtn.TensorNetwork, G: nx.Graph, regions: list[list[int]],
                     quantity="log_negativity", entropies: bool = True,
                     max_sites: int = 12, optimize=None, dense_max_n: int | str = "auto",
                     ask_before_contract: bool = False, progbar: bool = False
                     ) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
    r'''
    Correlations between REGIONS of the network: for every pair of regions
    $(R_i, R_j)$, $i < j$, a quantity of their joint reduced state (the rest of the
    network traced out), and optionally the entanglement entropy $S(R_i)$ of each
    region with everything else.

    Strategy as in the other `*_structure` functions (`entropy._rho_fn`): either
    the state is contracted once and every RDM traced from it, or each RDM of
    $R_i\cup R_j$ is contracted directly from the network. The
    RDM of $R_i\cup R_j$ is a dense $2^n\times 2^n$ matrix, $n = |R_i| + |R_j|$, so $n$ is
    capped by `max_sites` (12: $4096\times 4096$, 256 MB).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see `network.partial_trace`).
        G (nx.Graph or nx.MultiGraph): the graph (gives N; nodes 0..N-1).
        regions (list[list[int]]): disjoint, non-empty node sets; they need not
            cover the graph (uncovered nodes are traced out).
        quantity (str or callable): `"log_negativity"` (default; $E_N(R_i : R_j)$
            in bits, see `log_negativity_from_rho`), `"mi"` (mutual information
            $I(R_i : R_j)$ in bits), `"concurrence_bound"` (lower bound on the
            concurrence of $R_i$ and $R_j$, `concurrence_lower_bound_from_rho`; it
            adds the realignment test to the partial transpose), or a
            function `f(rho, pos_i, pos_j) -> float`
            of the unit-trace RDM of $R_i\cup R_j$ (rows in sorted node order) and
            the positions of $R_i$ and $R_j$ within it.
        entropies (bool): also return $S(R_i)$ in bits (default True). Computed
            from the smaller of $R_i$ and its complement (the global state is
            pure).
        max_sites (int): largest $|R_i| + |R_j|$ (and largest
            $\min(|R_i|, N - |R_i|)$ for entropies) allowed (default 12).
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).

    Returns:
        tuple[dict[tuple[int, int], float], dict[int, float]]:
            (`{(i, j): value}` for region indices $i < j$, in the order of `regions`,
            values cast to float; `{i: S(R_i)}` in bits, or `{}` if `entropies=False`).

    Raises:
        ValueError: if a region is empty, has nodes outside `0..N-1` or overlaps
            another; if `quantity` is an unknown string; if two regions
            together exceed `max_sites`; if entropies=True and some region and
            its complement both exceed `max_sites`; or if `net` carries
            holonomies and its state vanishes.

    Caveats:
        - `"log_negativity"` $= 0$ proves separability only when both regions are
          single nodes ($2\times 2$); `"concurrence_bound"` is only a lower bound.
        - A callable `quantity` must return a scalar (the result is cast to
          float).
        - On the dense path the full $2^N$ state is held in memory regardless
          of the region sizes (up to 2 GiB at $N = 27$).
    '''
    N = G.number_of_nodes()
    regions = _check_regions(regions, N)
    if callable(quantity):
        f = quantity
    elif quantity in _REGION_QUANTITIES:
        f = _REGION_QUANTITIES[quantity]
    else:
        raise ValueError(f"unknown quantity {quantity!r}; use 'log_negativity', 'mi', "
                         "'concurrence_bound' or a callable f(rho, pos_i, pos_j)")
    too_big = [(i, j) for i in range(len(regions)) for j in range(i + 1, len(regions))
               if len(regions[i]) + len(regions[j]) > max_sites]
    if too_big:
        raise ValueError(f"regions {too_big[0]} have more than max_sites={max_sites} nodes "
                         "together; use smaller regions or raise max_sites")
    if entropies:
        big = [i for i, R in enumerate(regions) if min(len(R), N - len(R)) > max_sites]
        if big:
            raise ValueError(f"region {big[0]} and its complement both exceed "
                             f"max_sites={max_sites}; pass entropies=False")
    subsets = [sorted(regions[i] + regions[j])
               for i in range(len(regions)) for j in range(i + 1, len(regions))]
    if entropies:
        subsets += [R if len(R) <= N - len(R) else [v for v in range(N) if v not in R]
                    for R in regions]
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar,
                  subsets=[s for s in subsets if s])
    values = {}
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            keep = sorted(regions[i] + regions[j])
            r = rho(keep)
            r = r / np.trace(r).real
            values[(i, j)] = float(f(r, [keep.index(a) for a in regions[i]],
                                     [keep.index(b) for b in regions[j]]))
    ent = {}
    if entropies:
        for i, R in enumerate(regions):
            side = R if len(R) <= N - len(R) else [v for v in range(N) if v not in R]
            ent[i] = entropy_from_rho(rho(side)) if side else 0.0
    return values, ent


def region_structure_from_graph(G: nx.Graph, regions: list[list[int]],
                                quantity="log_negativity", entropies: bool = True,
                                max_sites: int = 12, optimize=None, dense_max_n: int | str = "auto",
                                ask_before_contract: bool = False, progbar: bool = False,
                                simplify: bool = False
                                ) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
    r'''
    `region_structure` for the FLAT state ($j=1/2$, trivial holonomy) on G.
    Convenience wrapper: builds the network and calls `region_structure` (same
    arguments; `simplify` as in `network.flat_network`).

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops are allowed.
        regions (list[list[int]]): disjoint, non-empty node sets; they need not
            cover the graph (uncovered nodes are traced out).
        quantity (str or callable): `"log_negativity"` (default), `"mi"`,
            `"concurrence_bound"` or a function `f(rho, pos_i, pos_j) -> float`;
            see `region_structure`.
        entropies (bool): also return $S(R_i)$ in bits (default True).
        max_sites (int): largest $|R_i| + |R_j|$ (and largest
            $\min(|R_i|, N - |R_i|)$ for entropies) allowed (default 12).
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first
            (default False).
        progbar (bool): show a progress bar during the contraction (default
            False).
        simplify (bool): simplify the tensor network (network.flat_network;
            default False).

    Returns:
        tuple[dict[tuple[int, int], float], dict[int, float]]:
            (`{(i, j): value}` for region indices $i < j$; `{i: S(R_i)}` in bits, or `{}`
            if `entropies=False`), as in `region_structure`.

    Raises:
        ValueError: if G is not 4-valent or its nodes are not labelled
            0..N-1, or for any invalid argument listed in region_structure.
    '''
    net = flat_network(G, simplify=simplify)
    return region_structure(net, G, regions, quantity=quantity, entropies=entropies,
                            max_sites=max_sites, optimize=optimize, dense_max_n=dense_max_n,
                            ask_before_contract=ask_before_contract, progbar=progbar)
