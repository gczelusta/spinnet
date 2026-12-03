"""
Von Neumann entropies and mutual information of spin-network states.

Two exact strategies (picked automatically by the *_structure functions):
- N <= dense_max_n: contract |Psi> once, trace every RDM from the dense tensor;
- larger N: contract each RDM directly from the network (treewidth-bounded).
"""

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .network import (adjacent_pairs, contract_state, edges_to_pairs, flat_network,
                      get_path_optimizer, partial_trace, reduce_rho,
                      rho_from_state)


def entropy_from_rho(rho: np.ndarray, base: float = 2) -> float:
    '''
    Von Neumann entropy of a (possibly un-normalised) density matrix. rho is
    Hermitian PSD, so eigvalsh (real, sorted eigenvalues) is used.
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
    state tensor `psi` (see network.contract_state). The bra is psi.conj() with
    only the kept legs renamed, so the complementary legs are summed (traced).

    Use this to amortise ONE `contract_state` call over many entropies/MIs on
    the same state -- e.g. a cheap single-edge filter in a scan over graphs --
    when N is small enough for the dense state (the *_structure functions do
    the same internally below `dense_max_n`).

    Args:
        psi (qtn.Tensor): dense, normalised state tensor from
            network.contract_state, with open indices k0..k{N-1}.
        keep (list[int]): node indices of the kept subsystem.
        base (float): logarithm base (default: 2, i.e. bits).

    Returns:
        float: von Neumann entropy of the reduced state on `keep`.
    '''
    return entropy_from_rho(rho_from_state(psi, keep), base)


def entropy(net: qtn.TensorNetwork, nodes: list[int], boundary: list[int] = None,
            base: float = 2, optimize=None, ask_before_contract: bool = False, progbar: bool = False) -> float:
    """
    Von Neumann entropy of the reduced state on `nodes`, contracting the reduced
    density matrix directly from the network (no dense 2^N state). For computing
    MANY entropies on one state prefer the *_structure functions, which contract
    the state once and reuse it below the dense cutoff.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        nodes (list[int]): subsystem (node) indices.
        boundary (list[int]): boundary link indices to include (if any).
        base (float): logarithm base (default: 2, i.e. bits).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).

    Returns:
        float: von Neumann entropy.
    """
    rho = partial_trace(net, nodes, keep_boundary=boundary, optimize=optimize, ask_before_contract=ask_before_contract, progbar=progbar)
    return entropy_from_rho(rho, base)


def mutual_info(net: qtn.TensorNetwork, nodesA: list[int], nodesB: list[int],
                boundaryA: list[int] = None, boundaryB: list[int] = None,
                optimize=None) -> float:
    '''
    Mutual information I(A:B) = S(A) + S(B) - S(AB) between two subsystems.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        nodesA (list[int]): node indices of subsystem A.
        nodesB (list[int]): node indices of subsystem B.
        boundaryA (list[int]): boundary link indices of subsystem A.
        boundaryB (list[int]): boundary link indices of subsystem B.
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
    Returns:
        float: mutual information in bits.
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
    '''
    Pick the strategy for computing MANY reduced density matrices on one state:
    - N <= dense_max_n: contract |Psi> ONCE and trace each RDM from it (fast).
    - otherwise: contract each RDM directly from the network (scales past 2^N).
    Returns a callable `rho(nodes) -> np.ndarray` (row/col in sorted node order).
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
    '''
    Pick the entropy strategy for computing MANY entropies on one state
    (thin wrapper over _rho_fn). Returns a callable `ent(nodes) -> float`.
    '''
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)
    return lambda nodes: entropy_from_rho(rho(nodes))


def _site_entropy(rho_ab: np.ndarray, pos: int, base: float = 2) -> float:
    '''
    Entropy of ONE site of a pair density matrix, by tracing out the other one:
    S(a) from rho_ab instead of a second contraction (see network.reduce_rho).

    `rho_ab` is ordered as returned by partial_trace / rho_from_state, so
    pos 0 is the lower node label and pos 1 the higher one. Called only for
    nodes whose entropy is not known yet -- on later pairs it is skipped.
    '''
    return entropy_from_rho(reduce_rho(rho_ab, [pos], n_sites=2), base)


def mutual_information_structure(net: qtn.TensorNetwork, G: nx.Graph,
                                 full: bool = False, optimize=None,
                                 dense_max_n: int = 27, ask_before_contract: bool = False, progbar: bool = False) -> dict[tuple[int, int], float]:
    '''
    Mutual information for each edge of G (or each node pair if full=True).

    Only the PAIR density matrices are contracted: the single-node ones are
    obtained by tracing them (rho_a = Tr_b rho_ab), which costs nothing. This
    removes the N single-node contractions entirely -- see _pair_entropies.

    Contracts the state ONCE and reuses it for every reduced density matrix when
    N <= dense_max_n (far faster); for larger N falls back to per-RDM network
    contraction. See _rho_fn.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): graph representing the probed structure.
        full (bool): if True, MI for all node pairs; else for every pair of
            distinct adjacent nodes, once (self-loops and repeated parallel
            links are skipped; see network.adjacent_pairs).
        optimize (str or cotengra optimizer): contraction path for the
            large-N path (default: get_path_optimizer()).
        dense_max_n (int): contract the dense 2^N state once up to this N
            (default 27). Capped by memory: the dense state is 2^N float64
            beyond it the network path is
            cheap on low-treewidth graphs.
    Returns:
        dict[tuple[int, int], float]: pair -> mutual information (bits).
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
    '''
    Mutual-information structure of the FLAT state (j=1/2, trivial holonomy)
    on the graph G. Convenience wrapper: builds the network and calls
    mutual_information_structure.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops are allowed.
        full (bool): if True, MI for all node pairs; else for every pair of
            distinct adjacent nodes (see mutual_information_structure).
        optimize (str or cotengra optimizer): see mutual_information_structure.
        dense_max_n (int): see mutual_information_structure.
        ask_before_contract (bool): whether to ask before each contraction.
        progbar (bool): whether to show a progress bar.
    Returns:
        dict[tuple[int, int], float]: pair -> mutual information (bits).
    '''
    net = flat_network(G, simplify=simplify)
    return mutual_information_structure(net, G, full=full, optimize=optimize,
                                        dense_max_n=dense_max_n, ask_before_contract=ask_before_contract, progbar=progbar)
