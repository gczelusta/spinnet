r"""
Von Neumann entropies and mutual information of spin-network states.

Two exact strategies (picked automatically by the `*_structure` functions):

- $N \le$ `dense_max_n`: contract $|\Psi\rangle$ once, trace every RDM from the dense tensor;
- larger N: contract each RDM directly from the network (treewidth-bounded).
"""

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .network import (adjacent_pairs, contract_state, edges_to_pairs, flat_network,
                      get_path_optimizer, partial_trace, reduce_rho,
                      rho_from_state)


def entropy_from_rho(rho: np.ndarray, base: float = 2) -> float:
    r'''
    Von Neumann entropy of a (possibly un-normalised) density matrix. $\rho$ is
    Hermitian PSD, so eigvalsh (real, sorted eigenvalues) is used.

    Args:
        rho (np.ndarray): square Hermitian PSD matrix; it is divided by its
            (real) trace first, so any positive normalisation is accepted.
        base (float): logarithm base (default 2, i.e. bits; `np.e` gives nats).

    Returns:
        float: $-\sum_i p_i \log_{\mathrm{base}} p_i$ over the eigenvalues $p_i$ of $\rho / \mathrm{tr}\,\rho$.

    Caveats:
        - Eigenvalues $\le 10^{-12}$ (after normalisation) are dropped, which also
          discards small negative round-off eigenvalues.
        - A zero-trace matrix (vanishing state) gives NaN, not an error.
        - Hermiticity is not checked: eigvalsh reads only the lower triangle.
    '''
    # rho may come in un-normalised (trace = <Psi|Psi>); normalise here.
    rho = rho / np.trace(rho).real
    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    if base == 2:
        log_eigenvalues = np.log2(eigenvalues)
    elif base == np.e:
        log_eigenvalues = np.log(eigenvalues)
    else:
        log_eigenvalues = np.log(eigenvalues) / np.log(base)
    return float(-np.sum(eigenvalues * log_eigenvalues))


def entropy_from_state(psi: qtn.Tensor, keep: list[int], base: float = 2) -> float:
    '''
    Entropy of the reduced state on `keep`, traced from a pre-contracted dense
    state tensor `psi` (see network.contract_state). The bra is `psi.conj()` with
    only the kept legs renamed, so the complementary legs are summed (traced).

    Use this to amortise ONE `contract_state` call over many entropies/MIs on
    the same state -- e.g. a cheap single-edge filter in a scan over graphs --
    when N is small enough for the dense state (the `*_structure` functions do
    the same internally below `dense_max_n`).

    Args:
        psi (qtn.Tensor): dense, normalised state tensor from
            network.contract_state, with open indices `k0..k{N-1}`.
        keep (list[int]): node indices of the kept subsystem.
        base (float): logarithm base (default: 2, i.e. bits).

    Returns:
        float: von Neumann entropy of the reduced state on `keep` (bits for
            base 2).

    Caveats:
        - Each call costs $O(2^N)$ on the dense state, and `psi` itself is
          $O(2^N)$ in memory: small N only.
    '''
    return entropy_from_rho(rho_from_state(psi, keep), base)


def entropy(net: qtn.TensorNetwork, nodes: list[int], boundary: list[int] = None,
            base: float = 2, optimize=None, ask_before_contract: bool = False, progbar: bool = False) -> float:
    r"""
    Von Neumann entropy of the reduced state on `nodes`, contracting the reduced
    density matrix directly from the network (no dense $2^N$ state). For computing
    MANY entropies on one state prefer the `*_structure` functions, which contract
    the state once and reuse it below the dense cutoff.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see network.partial_trace).
        nodes (list[int]): subsystem (node) indices.
        boundary (list[int]): boundary link indices to include (if any).
        base (float): logarithm base (default: 2, i.e. bits).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
        ask_before_contract (bool): print the contraction tree and wait for
            Enter before contracting (default False; see partial_trace).
        progbar (bool): print status messages and a contraction progress bar
            (default False).

    Returns:
        float: von Neumann entropy (bits for base 2).

    Raises:
        ValueError: if the state of a network with holonomies vanishes (from
            partial_trace).

    Caveats:
        - On a network with holonomies every call does one extra contraction
          for the vanishing check (partial_trace's check=True).
    """
    rho = partial_trace(net, nodes, keep_boundary=boundary, optimize=optimize, ask_before_contract=ask_before_contract, progbar=progbar)
    return entropy_from_rho(rho, base)


def mutual_info(net: qtn.TensorNetwork, nodesA: list[int], nodesB: list[int],
                boundaryA: list[int] = None, boundaryB: list[int] = None,
                optimize=None) -> float:
    r'''
    Mutual information $I(A{:}B) = S(A) + S(B) - S(AB)$ between two subsystems.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see network.partial_trace).
        nodesA (list[int]): node indices of subsystem A.
        nodesB (list[int]): node indices of subsystem B.
        boundaryA (list[int]): boundary link indices of subsystem A.
        boundaryB (list[int]): boundary link indices of subsystem B.
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).

    Returns:
        float: mutual information in bits.

    Raises:
        ValueError: if the state of a network with holonomies vanishes (from
            partial_trace).

    Caveats:
        - Three independent RDM contractions (A, B, AB), plus three vanishing
          checks on a holonomy network; prefer mutual_information_structure
          for many pairs.
        - A and B must be disjoint; this is not checked. Bits only (no base
          argument); ask_before_contract/progbar are not exposed.
    '''
    if boundaryA is None:
        boundaryA = []
    if boundaryB is None:
        boundaryB = []
    return (entropy(net, nodesA, boundary=boundaryA, optimize=optimize)
            + entropy(net, nodesB, boundary=boundaryB, optimize=optimize)
            - entropy(net, nodesA + nodesB, boundary=boundaryA + boundaryB,
                      optimize=optimize))


def _rho_fn(net: qtn.TensorNetwork, N: int, dense_max_n: int, optimize,
            ask_before_contract: bool = False, progbar: bool = False):
    r'''
    Pick the strategy for computing MANY reduced density matrices on one state:

    - $N \le$ `dense_max_n`: contract $|\Psi\rangle$ ONCE and trace each RDM from it (fast).
    - otherwise: contract each RDM directly from the network (scales past $2^N$).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.
        N (int): number of nodes (decides the strategy).
        dense_max_n (int): largest N for the dense strategy.
        optimize (str or cotengra optimizer): contraction path of the network
            strategy (default None: get_path_optimizer()); unused by the dense one.
        ask_before_contract (bool): forwarded to partial_trace (network
            strategy only).
        progbar (bool): forwarded to partial_trace (network strategy only).

    Returns:
        callable: `rho(nodes) -> np.ndarray`, the RDM of the given nodes, row/col
            in sorted node order.

    Raises:
        ValueError: if the state of a network with holonomies vanishes; raised
            here on the dense path, by the first `rho` call on the network path.

    Caveats:
        - Normalisation differs by strategy: unit trace on the dense path,
          trace $\langle\Psi|\Psi\rangle$ (un-normalised) on the network path. Normalise
          before using the RDM as a state.
        - The dense path contracts the full $2^N$ state eagerly, at call time.
        - The network path checks for a vanishing state on the first RDM only.
    '''
    if N <= dense_max_n:
        psi = contract_state(net)
        return lambda nodes: rho_from_state(psi, list(nodes))
    if optimize is None:
        optimize = get_path_optimizer()
    # A network with holonomies is checked for a vanishing state on the first
    # RDM only (one extra contraction); flat networks are never checked.
    checked = [False]

    def rho(nodes):
        r = partial_trace(net, list(nodes), optimize=optimize,
                          ask_before_contract=ask_before_contract,
                          progbar=progbar, check=not checked[0])
        checked[0] = True
        return r
    return rho


def _entropy_fn(net: qtn.TensorNetwork, N: int, dense_max_n: int, optimize, ask_before_contract: bool = False, progbar: bool = False):
    r'''
    Pick the entropy strategy for computing MANY entropies on one state
    (thin wrapper over _rho_fn).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.
        N (int): number of nodes.
        dense_max_n (int): largest N for the dense strategy (see _rho_fn).
        optimize (str or cotengra optimizer): see _rho_fn.
        ask_before_contract (bool): see _rho_fn.
        progbar (bool): see _rho_fn.

    Returns:
        callable: `ent(nodes) -> float`, the von Neumann entropy in bits.

    Raises:
        ValueError: if the state of a network with holonomies vanishes (see
            _rho_fn).
    '''
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)
    return lambda nodes: entropy_from_rho(rho(nodes))


def _site_entropy(rho_ab: np.ndarray, pos: int, base: float = 2) -> float:
    r'''
    Entropy of ONE site of a pair density matrix, by tracing out the other one:
    $S(a)$ from $\rho_{ab}$ instead of a second contraction (see network.reduce_rho).

    `rho_ab` is ordered as returned by partial_trace / rho_from_state, so
    pos 0 is the lower node label and pos 1 the higher one. Called only for
    nodes whose entropy is not known yet -- on later pairs it is skipped.

    Args:
        rho_ab (np.ndarray): $4\times 4$ pair density matrix (any normalisation).
        pos (int): position of the site to keep, 0 or 1.
        base (float): logarithm base (default 2, i.e. bits).

    Returns:
        float: von Neumann entropy of the kept site.

    Caveats:
        - `pos` is a position, not a node label: pass 0 for the lower node.
    '''
    return entropy_from_rho(reduce_rho(rho_ab, [pos], n_sites=2), base)


def mutual_information_structure(net: qtn.TensorNetwork, G: nx.Graph,
                                 full: bool = False, optimize=None,
                                 dense_max_n: int = 27, ask_before_contract: bool = False, progbar: bool = False) -> dict[tuple[int, int], float]:
    r'''
    Mutual information for each edge of G (or each node pair if `full=True`).

    Only the PAIR density matrices are contracted: the single-node ones are
    obtained by tracing them ($\rho_a = \mathrm{Tr}_b\,\rho_{ab}$), which costs nothing. This
    removes the N single-node contractions entirely -- see _site_entropy.

    Contracts the state ONCE and reuses it for every reduced density matrix when
    $N \le$ `dense_max_n` (far faster); for larger N falls back to per-RDM network
    contraction. See _rho_fn.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): graph representing the probed structure.
        full (bool): if True, MI for all node pairs; else for every pair of
            distinct adjacent nodes, once (self-loops and repeated parallel
            links are skipped; see network.adjacent_pairs).
        optimize (str or cotengra optimizer): contraction path for the
            large-N path (default: get_path_optimizer()).
        dense_max_n (int): contract the dense $2^N$ state once up to this N
            (default 27). Capped by memory: the dense state has $2^N$ entries
            (float64, or complex128 with holonomies); beyond it the network
            path is cheap on low-treewidth graphs.
        ask_before_contract (bool): print each contraction tree and wait for
            Enter before contracting (network path only; default False).
        progbar (bool): print status messages and a contraction progress bar
            (network path only; default False).

    Returns:
        dict[tuple[int, int], float]: pair -> mutual information (bits). Keys
            as network.adjacent_pairs yields them: oriented as in `G.edges()` for
            `full=False`, `(i, j)` with $i < j$ for `full=True`.

    Raises:
        ValueError: if the state of a network with holonomies vanishes.

    Caveats:
        - `G` must be the graph `net` was built from (same nodes $0,\dots,N-1$); it is
          not validated against the network.
        - At the default `dense_max_n = 27` the dense state alone is 1 GiB (2 GiB
          complex), plus contraction intermediates; lower it on small machines
          (`dense_max_n=0` forces the network path).
        - A node on no probed pair (all its links self-loops) costs one extra
          single-node RDM (a full contraction on the network path).
    '''
    N = G.number_of_nodes()
    probed = adjacent_pairs(G, full=full)
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)

    ent1, ent2 = {}, {}
    for e in probed:
        a, b = (e[0], e[1]) if e[0] <= e[1] else (e[1], e[0])
        rho_ab = rho((a, b))
        ent2[e] = entropy_from_rho(rho_ab)
        if a not in ent1:
            ent1[a] = _site_entropy(rho_ab, 0)
        if b not in ent1:
            ent1[b] = _site_entropy(rho_ab, 1)
    # Nodes on no probed pair (e.g. a node whose links are all self-loops)
    # still need their own entropy.
    for v in range(N):
        if v not in ent1:
            ent1[v] = entropy_from_rho(rho([v]))
    return {e: ent1[e[0]] + ent1[e[1]] - ent2[e] for e in probed}


def mi_from_graph(G: nx.Graph, full: bool = False, optimize=None,
                  dense_max_n: int = 27, ask_before_contract: bool = False, progbar: bool = False, simplify: bool = False) -> dict[tuple[int, int], float]:
    r'''
    Mutual-information structure of the FLAT state ($j=1/2$, trivial holonomy)
    on the graph G. Convenience wrapper: builds the network and calls
    mutual_information_structure.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            $0,\dots,N-1$; parallel links and self-loops are allowed.
        full (bool): if True, MI for all node pairs; else for every pair of
            distinct adjacent nodes (see mutual_information_structure).
        optimize (str or cotengra optimizer): see mutual_information_structure.
        dense_max_n (int): see mutual_information_structure.
        ask_before_contract (bool): print each contraction tree and wait for
            Enter before contracting (network path only; default False).
        progbar (bool): print status messages and a contraction progress bar
            (network path only; default False).
        simplify (bool): simplify the flat network before contracting (see
            network.flat_network; default False).

    Returns:
        dict[tuple[int, int], float]: pair -> mutual information (bits), keyed
            as in mutual_information_structure.

    Raises:
        ValueError: if G is not 4-valent with nodes labelled $0,\dots,N-1$ (from
            network.check_four_valent).

    Caveats:
        - Always the flat state: for holonomies build the network with
          holonomy_network and call mutual_information_structure.
        - See mutual_information_structure for the memory of the default
          `dense_max_n = 27`.
    '''
    net = flat_network(G, simplify=simplify)
    return mutual_information_structure(net, G, full=full, optimize=optimize,
                                        dense_max_n=dense_max_n, ask_before_contract=ask_before_contract, progbar=progbar)
