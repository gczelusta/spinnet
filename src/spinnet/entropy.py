r"""
Von Neumann entropies and mutual information of spin-network states.

Two exact strategies (picked automatically by the `*_structure` functions):

- dense: contract $|\Psi\rangle$ once, trace every RDM from the dense tensor;
- network: contract each RDM directly from the network (treewidth-bounded).

The default `dense_max_n="auto"` picks the cheaper one per call from contraction
costs (see `_rho_fn`); an integer `dense_max_n` uses dense exactly when
$N \le$ `dense_max_n`.
"""

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .network import (_doubled_network, _rho_from_sorted, _sorted_state,
                      adjacent_pairs, contract_state, edges_to_pairs, flat_network,
                      get_path_optimizer, partial_trace, reduce_rho,
                      rho_from_state)

# Strategy choice for dense_max_n="auto" (see _choose_dense). Times measured on
# the benchmark machine (benchmarks/results/scaling_long.json and
# benchmarks/calibrate_auto.py); only their ratios matter for the choice.
AUTO_DENSE_MIN_N = 20       # dense without estimating: both paths are sub-second
AUTO_DENSE_MAX_N = 27       # memory guard: 2^27 amplitudes = 1 GiB (2 GiB complex)
NET_COST_PER_S = 2.0**35.1  # greedy contraction_cost units per second
NET_S_PER_RDM = 0.01        # per-RDM overhead of a network contraction (s)
DENSE_S_PER_AMP = 5.1e-9    # dense trace of one RDM, per amplitude (s)
AUTO_ORDER_SEED = 0         # fixed shuffle of the subsets in the early-stopping estimate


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
    the same internally on their dense path).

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


def _choose_dense(net: qtn.TensorNetwork, N: int, subsets, optimize) -> tuple[bool, dict]:
    r'''
    The `dense_max_n="auto"` rule: dense or network for this call, by estimated time.

    - $N \le$ `AUTO_DENSE_MIN_N`: dense (cheaper than estimating).
    - $N >$ `AUTO_DENSE_MAX_N`: network (the dense state would not fit).
    - otherwise the smaller of two estimates:
      network $= \sum_s \mathrm{cost}(s)/$`NET_COST_PER_S` $+ n\,$`NET_S_PER_RDM`, summed
      over the $n$ requested subsets $s$ with the greedy contraction cost of
      each RDM; dense $= \mathrm{cost}(\Psi)/$`NET_COST_PER_S` $+ n\,$`DENSE_S_PER_AMP`$\,2^N$
      (contract the state once, then one trace per RDM).

    The dense estimate is computed first (one greedy tree). The subsets are
    then visited in a fixed shuffled order, and the sum stops as soon as the
    partial network estimate reaches the dense one: every term is
    non-negative, so the decision is the same as with the full sum. Finding
    a path costs about 8 ms per RDM at $N \approx 24$, which is significant next to a
    dense run of 1–5 s, and the network estimate of a graph where dense wins
    usually passes the dense one after a fifth of the subsets. Extrapolating
    from a small sample instead would be wrong too often: the pair costs are
    heavy-tailed (one pair can carry a third of the total). When network
    wins, all paths have been found and are reused, so nothing is wasted.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.
        N (int): number of nodes.
        subsets (list of node tuples or None): the RDMs the caller will
            request. None keeps the old rule (dense for $N \le$ `AUTO_DENSE_MAX_N`).
        optimize: the caller's contraction path optimizer; greedy paths found
            for the estimate are returned for reuse only when it is None.

    Returns:
        tuple[bool, dict]: whether to use the dense path, and
            sorted node tuple -> greedy contraction path, for reuse by the
            network path (empty when dense is chosen or paths are not reusable).
    '''
    if N <= AUTO_DENSE_MIN_N:
        return True, {}
    if N > AUTO_DENSE_MAX_N:
        return False, {}
    if subsets is None:
        return True, {}
    keys = list(dict.fromkeys(tuple(sorted(s)) for s in subsets))
    if not keys:
        return True, {}
    outer = net.outer_inds()
    state_tree = net.contraction_tree(optimize='greedy', output_inds=outer)
    amplitudes = float(np.prod([net.ind_size(ix) for ix in outer], dtype=float))
    t_dense = (float(state_tree.contraction_cost()) / NET_COST_PER_S
               + len(keys) * DENSE_S_PER_AMP * amplitudes)
    t_net = len(keys) * NET_S_PER_RDM          # lower bound, raised term by term
    if t_dense <= t_net:
        return True, {}
    paths = {}
    for i in np.random.default_rng(AUTO_ORDER_SEED).permutation(len(keys)):
        key = keys[i]
        tn, row, col = _doubled_network(net, list(key))
        tree = tn.contraction_tree(optimize='greedy', output_inds=tuple(row + col))
        t_net += float(tree.contraction_cost()) / NET_COST_PER_S
        if t_dense <= t_net:                   # remaining terms only add
            return True, {}
        paths[key] = tree.get_path()
    return False, (paths if optimize is None else {})


def _rho_fn(net: qtn.TensorNetwork, N: int, dense_max_n, optimize,
            ask_before_contract: bool = False, progbar: bool = False,
            subsets=None):
    r'''
    Pick the strategy for computing MANY reduced density matrices on one state:

    - dense: contract $|\Psi\rangle$ ONCE and trace each RDM from it;
    - network: contract each RDM directly from the network (scales past $2^N$).

    With `dense_max_n="auto"` the choice is `_choose_dense`'s, from the
    contraction costs of the requested `subsets`; with an integer, dense
    exactly when $N \le$ `dense_max_n`.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.
        N (int): number of nodes.
        dense_max_n (int or "auto"): the strategy rule (see above).
        optimize (str or cotengra optimizer): contraction path of the network
            strategy (default None: get_path_optimizer()); unused by the dense one.
        ask_before_contract (bool): forwarded to partial_trace (network
            strategy only).
        progbar (bool): forwarded to partial_trace (network strategy only).
        subsets (list of node tuples or None): the RDMs that will be requested,
            for the "auto" estimate. Other subsets may still be requested.

    Returns:
        callable: `rho(nodes) -> np.ndarray`, the RDM of the given nodes, row/col
            in sorted node order.

    Raises:
        ValueError: if `dense_max_n` is neither an integer nor "auto"; if the
            state of a network with holonomies vanishes (raised here on the
            dense path, by the first `rho` call on the network path).

    Caveats:
        - Normalisation differs by strategy: unit trace on the dense path,
          trace $\langle\Psi|\Psi\rangle$ (un-normalised) on the network path. Normalise
          before using the RDM as a state.
        - The dense path contracts the full $2^N$ state eagerly, at call time.
        - The network path checks for a vanishing state on the first RDM only.
        - With "auto" the greedy paths of the estimate are reused for the
          network contractions when `optimize` is None; a custom `optimize`
          is used as given (the estimate is still greedy).
    '''
    paths = {}
    if isinstance(dense_max_n, str):
        if dense_max_n != "auto":
            raise ValueError(f'dense_max_n must be an integer or "auto", not {dense_max_n!r}')
        use_dense, paths = _choose_dense(net, N, subsets, optimize)
    else:
        use_dense = N <= dense_max_n
    if use_dense:
        state = _sorted_state(contract_state(net))
        return lambda nodes: _rho_from_sorted(*state, list(nodes))
    if optimize is None:
        optimize = get_path_optimizer()
    # A network with holonomies is checked for a vanishing state on the first
    # RDM only (one extra contraction); flat networks are never checked.
    checked = [False]

    def rho(nodes):
        opt = paths.get(tuple(sorted(nodes)), optimize)
        r = partial_trace(net, list(nodes), optimize=opt,
                          ask_before_contract=ask_before_contract,
                          progbar=progbar, check=not checked[0])
        checked[0] = True
        return r
    return rho


def _entropy_fn(net: qtn.TensorNetwork, N: int, dense_max_n, optimize, ask_before_contract: bool = False, progbar: bool = False,
                subsets=None):
    r'''
    Pick the entropy strategy for computing MANY entropies on one state
    (thin wrapper over _rho_fn).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.
        N (int): number of nodes.
        dense_max_n (int or "auto"): strategy rule (see _rho_fn).
        optimize (str or cotengra optimizer): see _rho_fn.
        ask_before_contract (bool): see _rho_fn.
        progbar (bool): see _rho_fn.
        subsets (list of node tuples or None): see _rho_fn.

    Returns:
        callable: `ent(nodes) -> float`, the von Neumann entropy in bits.

    Raises:
        ValueError: if the state of a network with holonomies vanishes (see
            _rho_fn).
    '''
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar,
                  subsets=subsets)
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
                                 dense_max_n: int | str = "auto", ask_before_contract: bool = False, progbar: bool = False) -> dict[tuple[int, int], float]:
    r'''
    Mutual information for each edge of G (or each node pair if `full=True`).

    Only the PAIR density matrices are contracted: the single-node ones are
    obtained by tracing them ($\rho_a = \mathrm{Tr}_b\,\rho_{ab}$), which costs nothing. This
    removes the N single-node contractions entirely -- see _site_entropy.

    Either contracts the state ONCE and traces every reduced density matrix from
    it, or contracts each one from the network, whichever `dense_max_n` picks
    (by default the cheaper by contraction cost). See _rho_fn.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): graph representing the probed structure.
        full (bool): if True, MI for all node pairs; else for every pair of
            distinct adjacent nodes, once (self-loops and repeated parallel
            links are skipped; see network.adjacent_pairs).
        optimize (str or cotengra optimizer): contraction path for the
            large-N path (default: get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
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
        - "auto" allows the dense path up to $N = 27$, where the state alone is
          1 GiB (2 GiB complex), plus intermediates; pass a smaller integer
          `dense_max_n` on small machines (`dense_max_n=0` forces the network
          path).
        - A node on no probed pair (all its links self-loops) costs one extra
          single-node RDM (a full contraction on the network path).
    '''
    N = G.number_of_nodes()
    probed = adjacent_pairs(G, full=full)
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar,
                  subsets=probed)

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
                  dense_max_n: int | str = "auto", ask_before_contract: bool = False, progbar: bool = False, simplify: bool = False) -> dict[tuple[int, int], float]:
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
        dense_max_n (int or "auto"): see mutual_information_structure.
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
        - See mutual_information_structure for the memory of the dense path.
    '''
    net = flat_network(G, simplify=simplify)
    return mutual_information_structure(net, G, full=full, optimize=optimize,
                                        dense_max_n=dense_max_n, ask_before_contract=ask_before_contract, progbar=progbar)
