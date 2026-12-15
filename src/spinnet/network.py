r"""
Building and contracting the spin-network tensor network.

Conventions (shared by the whole package, including `spinnet.engine`):

- nodes are labelled $0,\dots,N-1$; each 4-valent node contributes one iota tensor
  with an open qubit index `k{i}` and four leg slots;
- a *leg index* is `4*node + slot`, slot $\in\{0, 1, 2, 3\}$, assigned to the edges
  of a node in the order the edge list visits them (`edges_to_pairs`);
- link tensors sit on edges and join two leg indices.

Graphs may be simple (`nx.Graph`) or multigraphs (`nx.MultiGraph`): parallel
links and self-loops are allowed everywhere in the package (a self-loop uses
two slots of its node; `G.degree` counts it twice). Pairs of nodes -- for MI,
RDMs and symmetry -- are always distinct nodes $u \ne v$, each listed once however
many links join them (`adjacent_pairs`).

Only closed networks are supported: every slot of every node is joined to a
link. Open slots (free links) are rejected by `edges_to_pairs` and
`get_network`, and the RDM functions refuse states with open indices other
than the node qubits `k{i}`.
"""

import re
import warnings

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .tensors import get_iota, singlet

#: Tag of the link tensors whose state is not the (plus or minus) singlet, i.e.
#: links carrying a non-trivial holonomy. Tags survive `full_simplify` as a
#: union, so a network is flat exactly when no tensor carries this tag.
HOLONOMY_TAG = 'holonomy'

#: A state whose norm is below this fraction of the norm of its flat counterpart
#: (same graph and slots, every link the singlet) is treated as vanishing. Flat
#: states never vanish, and for random holonomies the ratio stays O(0.1) at
#: N ~ 20, decaying only slowly with N; a vanishing state gives round-off, ~1e-16.
VANISHING_TOL = 1e-10


def index_sort_key(ix: str) -> tuple:
    r'''
    Sort key putting index names in NUMERIC order of their digit groups.

    Plain `sorted` on quimb index names is lexicographic, so it orders
    `'k0', 'k1', 'k10', 'k11', 'k2', ...` -- silently permuting the axes of a
    dense state for $N \ge 11$ (and of its qubit labels). This key gives
    `'k0', 'k1', ..., 'k9', 'k10', 'k11'`.

    Args:
        ix (str): index name, e.g. `'k10'`.

    Returns:
        tuple: comparable key, digit groups compared as integers and the rest
            as text (the two are tagged so they never compare against each other).

    Caveats:
        - Use it as `sorted(names, key=index_sort_key)` everywhere index names
          are ordered; a plain `sorted` is wrong as soon as $N \ge 11$.
    '''
    return tuple((0, int(p)) if p.isdigit() else (1, p)
                 for p in re.split(r'(\d+)', ix))


def _check_closed(inds) -> None:
    '''
    Raise ValueError if a state has open indices other than the node qubits.

    Args:
        inds (iterable[str]): the open (outer) index names of a state or network.

    Raises:
        ValueError: if some index is not named `k<digits>`, e.g. an
            unconnected leg `m{i}_{slot+1}`: open spin networks are not supported.
    '''
    extra = [ix for ix in inds if not re.fullmatch(r'k\d+', ix)]
    if extra:
        raise ValueError(f"open indices other than the node qubits k{{i}}: "
                         f"{sorted(extra, key=index_sort_key)[:8]}; open spin "
                         "networks (free links) are not supported")


def edges_to_pairs(edges: list[tuple[int, int]], N: int = None) -> list[tuple[int, int]]:
    r'''
    Convert the edge list of a spin network to the list of leg-index pairs
    (links). Canonical version: leg
    index = `4*node + slot`, slots consumed in edge-list order.

    Repeated edges (parallel links) and self-loops `(u, u)` are allowed; a
    self-loop takes two consecutive slots of its node.

    Args:
        edges (list of tuple of int): Edges of the spin network, `(u, v)` or
            `(u, v, ...)` (extra entries such as MultiGraph keys are ignored).
            Their order fixes the slot assignment.
        N (int): Number of nodes; default None computes it as `len(edges)//2`
            (a closed 4-valent graph has $2N$ links).

    Returns:
        list of tuple of int: One `(leg, leg)` pair per edge, aligned with
            `edges`; the first leg is at $u$, the second at $v$.

    Raises:
        IndexError: if a node label is outside $0,\dots,N-1$.
        ValueError: if a node does not have exactly 4 link ends (a self-loop
            counts twice): open slots (free links) are not supported.

    Caveats:
        - The slot order, hence the wiring and each node's qubit basis, is
          fixed by the edge-list order: reordering the edges changes the state
          by local unitaries (MI unchanged, state vectors and RDM entries not).
        - Nodes must be integers $0,\dots,N-1$.

    Usage example:
        >>> edges_to_pairs([(0, 1), (0, 4), (0, 3), (0, 2), (1, 2), (1, 4), (1, 3), (2, 4), (2, 3), (3, 4)])
        [(0, 4), (1, 16), (2, 12), (3, 8), (5, 9), (6, 17), (7, 13), (10, 18), (11, 14), (15, 19)]
        >>> edges_to_pairs([(0, 0), (0, 0)])          # one node with two loops
        [(0, 1), (2, 3)]
    '''
    edges = list(edges)
    if N is None:
        N = len(edges) // 2
    counter = N * [0]
    pairs = []
    for e in edges:
        u, v = int(e[0]), int(e[1])
        for x in (u, v):
            if not 0 <= x < N:
                raise IndexError(f"node {x} of edge {tuple(e)} is outside 0..{N - 1}")
        # Take the slot at u before taking the one at v: for a self-loop (u == v)
        # the two ends must occupy two different slots of the same node.
        p = 4 * u + counter[u]
        counter[u] += 1
        q = 4 * v + counter[v]
        counter[v] += 1
        for x in (u, v):
            if counter[x] > 4:
                raise ValueError(f"node {x} has more than 4 link ends (edge {tuple(e)}); "
                                 "a spin-network node is 4-valent")
        pairs.append((p, q))
    short = {v: c for v, c in enumerate(counter) if c < 4}
    if short:
        raise ValueError(f"nodes with fewer than 4 link ends: {short}; open spin "
                         "networks (free links) are not supported")
    return pairs


def pairs_to_edges(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    '''
    Convert the list of leg-index pairs (links) back to the node edge list.

    Args:
        pairs (list of tuple of int): List of links (leg-index pairs, leg
            index = `4*node + slot`).

    Returns:
        list of tuple of int: one `(node, node)` edge per link, aligned with and
            oriented as `pairs` (self-loops give `(u, u)`).

    Caveats:
        - Slot information is lost: `edges_to_pairs(pairs_to_edges(p))` returns
          `p` only if the slots of `p` were assigned in edge-list order (not,
          e.g., for the `spec["pairs"]` of `build_circuit`).
    '''
    return [(p // 4, q // 4) for p, q in pairs]


def get_network(link_states: list[np.ndarray], pairs: list[tuple[int, int]],
                iota: np.ndarray, N: int = None, simplify: bool = False) -> qtn.TensorNetwork:
    r'''
    Create the tensor network of a spin-network state from link states, links
    (leg-index pairs) and the intertwiner tensor.

    Link states other than plus or minus the singlet are tagged HOLONOMY_TAG:
    such networks are checked for a vanishing state when contracted, and the
    symmetry-reduced functions warn about them (their reduction assumes the
    flat state). For holonomies on the links of a graph use holonomy_network.

    Args:
        link_states (list of np.ndarray): One `(2, 2)` link state per link,
            aligned with `pairs`; row index = leg p, column index = leg q of
            the link `(p, q)`.
        pairs (list of tuple of int): List of links (see edges_to_pairs).
        iota (np.ndarray): Intertwiner tensor, shape `(2, 2, 2, 2, 2)` (axis 0
            the qubit, axes 1..4 the slots), used for every node.
        N (int): Number of nodes; default None computes it as
            `len(link_states)//2` (closed 4-regular network).
        simplify (bool): run quimb's `full_simplify_` on the network before
            returning it (default False).

    Returns:
        qtn.TensorNetwork: Tensor network for $|\Psi\rangle$ (un-normalised), open
            indices `k0..k{N-1}`; node tensors are tagged `str(i)` and `'i'`, link
            tensors `'gh'` (plus `HOLONOMY_TAG` if not flat).

    Raises:
        ValueError: unless `pairs` uses every leg $0,\dots,4N-1$ exactly once:
            open slots (free links) are not supported.

    Caveats:
        - With simplify=True and non-flat links the link tensors are merged
          away, so the vanishing check can no longer run (it only warns); use
          holonomy_network(..., simplify=True), which checks first.
        - Flatness is tested with atol $10^{-12}$: a singlet times any phase other
          than $\pm 1$ is tagged HOLONOMY_TAG.
    '''
    if N is None:
        N = len(link_states) // 2
    legs = sorted(int(x) for pq in pairs for x in pq)
    if legs != list(range(4 * N)):
        free = sorted(set(range(4 * N)) - set(legs))
        raise ValueError(f"the links must use every leg 0..{4 * N - 1} exactly once "
                         f"(unconnected legs: {free[:8]}{'...' if len(free) > 8 else ''}); "
                         "open spin networks (free links) are not supported")
    iotas = [qtn.Tensor(data=iota,
                        inds=['k' + str(i), 'm' + str(i) + '_1', 'm' + str(i) + '_2',
                              'm' + str(i) + '_3', 'm' + str(i) + '_4'],
                        tags=[str(i), 'i']) for i in range(N)]
    sing = singlet()
    ghs = [qtn.Tensor(data=link_states[i],
                      inds=['g' + str(i) + '_1', 'g' + str(i) + '_2'],
                      tags=['gh'] if _is_flat_link(link_states[i], sing)
                      else ['gh', HOLONOMY_TAG])
           for i in range(len(link_states))]
    for i, (p, q) in enumerate(pairs):
        qtn.connect(iotas[p // 4], ghs[i], p % 4 + 1, 0)
        qtn.connect(iotas[q // 4], ghs[i], q % 4 + 1, 1)
    tn = qtn.TensorNetwork(iotas + ghs)
    if simplify:
        tn.full_simplify_()
    return tn


def _is_flat_link(link_state, sing) -> bool:
    '''
    True if a link state is plus or minus the singlet (a flat link).

    Args:
        link_state (array_like): the `(2, 2)` link state.
        sing (np.ndarray): the singlet, as returned by `singlet()`.

    Returns:
        bool: True if `link_state` has the singlet's shape and equals `+sing` or
            `-sing` to atol $10^{-12}$.
    '''
    a = np.asarray(link_state)
    if a.shape != sing.shape:
        return False
    return bool(np.allclose(a, sing, atol=1e-12) or np.allclose(a, -sing, atol=1e-12))


def _has_holonomies(net: qtn.TensorNetwork) -> bool:
    '''
    True if some link of the network carries a non-trivial holonomy.

    Args:
        net (qtn.TensorNetwork): a network built by get_network (or a
            flat_network / holonomy_network wrapper), simplified or not.

    Returns:
        bool: True if any tensor carries HOLONOMY_TAG.

    Caveats:
        - Relies on the tag set by get_network: a network assembled by hand
          without it is treated as flat and never checked for vanishing.
    '''
    return HOLONOMY_TAG in net.tags


def _flat_counterpart(net: qtn.TensorNetwork):
    '''
    Copy of `net` with every link state replaced by the singlet: the flat state
    on the same graph and slots, used as the norm scale of the vanishing check.
    None if the link tensors are no longer separate (a simplified network).

    Args:
        net (qtn.TensorNetwork): network whose link tensors are tagged 'gh'.

    Returns:
        qtn.TensorNetwork or None: the flat copy (link tensors set to the
            singlet, HOLONOMY_TAG dropped, complex dtype kept), or None if there
            are no 'gh' tensors or any of them is not a bare `(2, 2)` link tensor.
    '''
    links = [t for t in net if 'gh' in t.tags]
    if not links or any(t.shape != (2, 2) or 'i' in t.tags for t in links):
        return None
    flat = net.copy()
    sing = singlet()
    for t in flat:
        if 'gh' in t.tags:
            t.modify(data=sing.astype(np.result_type(t.dtype, sing.dtype)),
                     tags=['gh'])
    return flat


def _check_nonvanishing(net: qtn.TensorNetwork, norm2: float, optimize=None) -> None:
    r'''
    Raise ValueError if the state of a network with holonomies vanishes.

    `norm2` is $\langle\Psi|\Psi\rangle$, already known to the caller (the trace of an RDM or
    the norm of a contracted state). It is compared with the norm of the flat
    counterpart of the network (one extra contraction); flat networks are never
    checked, because a flat state never vanishes.

    Args:
        net (qtn.TensorNetwork): the network whose state is checked.
        norm2 (float or complex): $\langle\Psi|\Psi\rangle$ of `net`; only its real part is used.
        optimize (str or cotengra optimizer): contraction path for the flat
            reference contraction (default None: get_path_optimizer()).

    Raises:
        ValueError: if `Re(norm2) <= VANISHING_TOL**2` times the flat norm, i.e.
            $\lVert\Psi\rVert / \lVert\Psi_\mathrm{flat}\rVert \le 10^{-10}$.

    Caveats:
        - If the link tensors were simplified away, it only issues a
          UserWarning and returns without checking.
        - The flat reference costs one full contraction of the network (an RDM
          of node 0), comparable to one pair RDM.
    '''
    if not _has_holonomies(net):
        return
    flat = _flat_counterpart(net)
    if flat is None:
        warnings.warn("cannot check whether this state vanishes: the link "
                      "tensors of the network were simplified away; build it "
                      "with holonomy_network(..., simplify=True), which checks "
                      "before simplifying", UserWarning, stacklevel=3)
        return
    ref2 = float(np.real(np.trace(partial_trace(flat, [0], optimize=optimize,
                                                check=False))))
    if not np.real(norm2) > VANISHING_TOL ** 2 * ref2:
        ratio = np.sqrt(max(float(np.real(norm2)), 0.0) / ref2)
        raise ValueError(
            f"the state vanishes (|Psi| / |Psi_flat| = {ratio:.1e}): this "
            "holonomy assignment defines no state")


def _resolve_holonomies(G: nx.Graph, holonomies: dict, links: list) -> list:
    r'''
    The holonomy of every oriented link in `links`, or None for the identity.

    Keys follow the convention of build_circuit: `(u, v)` or, for a MultiGraph,
    `(u, v, key)` is the link oriented from $u$ to $v$, and its holonomy acts on the
    leg at $v$. A key given in the opposite orientation contributes the inverse
    $h^\dagger$. A bare `(u, v)` key may be used for a pair joined by a single link.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph.
        holonomies (dict or None): `{key: h}`, $h$ a $2\times 2$ unitary.
        links (list of tuple): oriented links `(u, v)` or `(u, v, key)`.

    Returns:
        list: one $2\times 2$ complex array or None per link, aligned with `links`.

    Raises:
        ValueError: for a key that matches no link, a bare key on parallel
            links, one link's holonomy given more than once (as `(u, v)` and
            `(v, u)`, or keyed and bare), or a value that is not a $2\times 2$ unitary
            matrix (atol $10^{-10}$).
    '''
    if not holonomies:
        return [None] * len(links)
    used = set()
    out = []
    for e in links:
        a, b, rest = e[0], e[1], tuple(e[2:])
        # Every key that names this link: keyed (multigraph) forms first, then
        # bare (u, v) forms; each in both orientations (a self-loop has one).
        keyed = [((a, b) + rest, False), ((b, a) + rest, True)] if rest else []
        bare = [((a, b), False), ((b, a), True)]
        found, seen = [], set()
        for key, inverse in keyed + bare:
            if key in holonomies and key not in seen:
                seen.add(key)
                found.append((key, inverse))
        if any(len(key) == 2 for key, _ in found) and G.number_of_edges(a, b) > 1:
            raise ValueError(
                f"holonomy given for {(a, b)} but there are "
                f"{G.number_of_edges(a, b)} links between them; "
                "key parallel links as (u, v, key)")
        if len(found) > 1:
            raise ValueError(f"holonomy of link {e} given more than once, as "
                             f"{[key for key, _ in found]}; give it once")
        if not found:
            out.append(None)
            continue
        key, inverse = found[0]
        used.add(key)
        h = (holonomies[key], inverse)
        m = np.asarray(h[0], dtype=complex)
        if m.shape != (2, 2) or not np.allclose(m @ m.conj().T, np.eye(2), atol=1e-10):
            raise ValueError(f"holonomy of link {e} must be a 2x2 unitary matrix")
        out.append(m.conj().T if h[1] else m)
    unknown = [k for k in holonomies if k not in used]
    if unknown:
        raise ValueError(f"holonomies given for links not in the graph: {unknown}")
    return out


def check_four_valent(G: nx.Graph) -> None:
    r'''
    Raise ValueError unless G is a closed 4-valent (multi)graph with nodes
    labelled $0,\dots,N-1$. Self-loops count twice towards the degree.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph to validate.

    Raises:
        ValueError: if the nodes are not exactly $0,\dots,N-1$, or if some node does
            not have degree 4.

    Caveats:
        - Node labels of mixed, non-comparable types raise TypeError from
          `sorted` rather than ValueError. Connectivity is not checked.
    '''
    N = G.number_of_nodes()
    if sorted(G.nodes()) != list(range(N)):
        raise ValueError("nodes must be labelled 0..N-1 "
                         "(use nx.convert_node_labels_to_integers)")
    bad = {v: d for v, d in G.degree() if d != 4}
    if bad:
        raise ValueError(f"every node must be 4-valent (a self-loop counts twice); "
                         f"degrees found: {bad}")


def adjacent_pairs(G: nx.Graph, full: bool = False) -> list[tuple[int, int]]:
    r'''
    The node pairs probed by the MI / RDM functions.

    `full=False`: every pair of DISTINCT adjacent nodes, once, oriented and ordered
    as `G.edges()` first yields it (self-loops and repeated parallel links are
    skipped). For a simple graph without loops this is exactly `list(G.edges())`,
    so results keyed by these pairs are unchanged for simple graphs.

    `full=True`: all node pairs, as `nx.complete_graph(N).edges()` yields them.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph, nodes labelled $0,\dots,N-1$.
        full (bool): all node pairs instead of adjacent ones (default False).

    Returns:
        list[tuple[int, int]]: node pairs $u \ne v$, each once. For `full=False`
            oriented as in `G.edges()`; for `full=True` always `(i, j)` with $i < j$.

    Caveats:
        - With `full=True` the orientation can differ from `G.edges()` (e.g. `(1, 3)`
          for an edge yielded as `(3, 1)`), so results keyed by these pairs may
          not be indexable by `G.edges()`.
    '''
    if full:
        return list(nx.complete_graph(G.number_of_nodes()).edges())
    seen, out = set(), []
    for e in G.edges():
        u, v = e[0], e[1]
        if u == v:
            continue
        key = (u, v) if u <= v else (v, u)
        if key not in seen:
            seen.add(key)
            out.append((u, v))
    return out


def is_simple(G: nx.Graph) -> bool:
    '''
    True if G has neither parallel links nor self-loops.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph.

    Returns:
        bool: False if G has a self-loop, or is a MultiGraph with a repeated
            link; True otherwise (a MultiGraph without repeats is simple).
    '''
    if nx.number_of_selfloops(G):
        return False
    if G.is_multigraph():
        return all(G.number_of_edges(u, v) == 1 for u, v in G.edges())
    return True


def flat_network(G: nx.Graph, simplify: bool = False) -> qtn.TensorNetwork:
    r'''
    Tensor network of the FLAT state ($j=1/2$, trivial holonomy) on the graph G:
    every link carries the singlet, every node the 4-valent $j=1/2$ iota.
    For non-trivial holonomies use holonomy_network.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            $0,\dots,N-1$; parallel links and self-loops are allowed.
        simplify (bool): Whether to simplify the tensor network (quimb
            `full_simplify_`; default False).

    Returns:
        qtn.TensorNetwork: network for $|\Psi_\Gamma\rangle$ (un-normalised, real),
            open indices `k0..k{N-1}`.

    Raises:
        ValueError: from check_four_valent, if G is not 4-valent or its nodes
            are not labelled $0,\dots,N-1$.

    Caveats:
        - Slots are assigned in G.edges() order, so the same graph with edges
          added in another order gives a state differing by local unitaries
          (MI unchanged; state vectors, RDM entries and slot-specific geometry
          change).
    '''
    check_four_valent(G)
    pairs = edges_to_pairs(G.edges())
    link_states = [singlet() for _ in range(len(pairs))]
    return get_network(link_states, pairs, get_iota(), N=G.number_of_nodes(), simplify=simplify)


def holonomy_network(G: nx.Graph, holonomies: dict = None,
                     simplify: bool = False, optimize=None) -> qtn.TensorNetwork:
    r'''
    Tensor network of the $j=1/2$ state on G with SU(2) holonomies on its links.

    The link oriented $u \to v$ carries the matrix `singlet @ h.T`, i.e. the singlet
    with the holonomy $h$ acting on the leg at $v$; links without a holonomy carry
    the singlet, so holonomies=None gives the flat state (as flat_network).
    Slots follow `edges_to_pairs(G.edges())`, as in flat_network.

    Gauge transformations $h \mapsto g_v\, h\, g_u^{-1}$ leave the state unchanged; they
    can set the holonomies on a spanning tree to the identity, leaving $N+1$ of
    the $2N$ links with holonomies. A holonomy on a single link (identity on all
    others) only multiplies the state by $\mathrm{tr}(h)/2$, and the state vanishes when
    $\mathrm{tr}(h) = 0$. The symmetry-reduced functions assume the flat state and warn
    for networks with holonomies: use the plain functions for them.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            $0,\dots,N-1$; parallel links and self-loops are allowed.
        holonomies (dict): `{(u, v): h}`, $h$ a $2\times 2$ unitary, for the link oriented $u \to v$,
            or `(u, v, key)` for a MultiGraph; a key given as `(v, u)` contributes
            the inverse $h^\dagger$. Same convention as build_circuit. Default
            None (no holonomies: the flat state).
        simplify (bool): simplify the network (default False). The vanishing
            check below then runs here, before simplification merges the link
            tensors.
        optimize (str or cotengra optimizer): contraction path for that check
            (default None: get_path_optimizer(), i.e. greedy). Unused unless
            simplify=True and some link carries a holonomy.

    Returns:
        qtn.TensorNetwork: network for $|\Psi\rangle$, open indices `k0..k{N-1}`.

    Raises:
        ValueError: if G is not 4-valent with nodes $0,\dots,N-1$ (check_four_valent),
            for invalid holonomy keys or values (see _resolve_holonomies), or,
            with simplify=True, if the state vanishes. Without simplify the
            vanishing check runs when the network is first contracted.

    Caveats:
        - Without simplify, the vanishing check runs only in contract_state,
          get_state_tensor(normalize=True) and partial_trace(check=True); with
          check=False or normalize=False a vanishing state yields round-off.
        - The `*_symmetric` functions are wrong in general for these states,
          even for a uniform holonomy (they warn); use the plain functions.
        - The network is complex whenever a holonomy is given (values are cast
          to complex), doubling the memory of dense paths.

    Usage example:
        >>> G = nx.complete_graph(5)
        >>> h = np.array([[np.cos(0.7), -1j * np.sin(0.7)],
        ...               [-1j * np.sin(0.7), np.cos(0.7)]])
        >>> net = holonomy_network(G, {e: h for e in G.edges()})
    '''
    check_four_valent(G)
    edges = list(G.edges(keys=True)) if G.is_multigraph() else list(G.edges())
    hols = _resolve_holonomies(G, holonomies, edges)
    pairs = edges_to_pairs(G.edges())
    sing = singlet()
    link_states = [sing if h is None else sing @ h.T for h in hols]
    net = get_network(link_states, pairs, get_iota(), N=G.number_of_nodes())
    if simplify:
        if _has_holonomies(net):
            norm2 = np.trace(partial_trace(net, [0], optimize=optimize, check=False))
            _check_nonvanishing(net, norm2, optimize=optimize)
        net.full_simplify_()
    return net


def get_path_optimizer():
    r'''
    Default contraction-path strategy for the per-RDM network contraction (the
    large-N fallback in the `*_structure` functions, and the standalone
    partial_trace/entropy/mutual_info helpers).

    Returns the cheap, near-instant `'greedy'` path finder. We deliberately do NOT
    default to cotengra's ReusableHyperOptimizer: each reduced density matrix has a
    different open-index set, so its cached path almost never hits, and one hyperopt
    *search* costs seconds -- thousands of times more than the tiny contraction it
    optimises.

    `'greedy'` (not opt_einsum's `'auto'`) because the doubled network has $\sim 6N$ tensors,
    far above the size where `'auto'` would run its expensive optimal/branch search --
    `'auto'` collapses to greedy there anyway, so it only adds dispatch overhead.
    For a genuinely large, high-treewidth single contraction you can still pass an
    explicit cotengra optimizer via `optimize=`.

    Returns:
        str: `'greedy'`.

    Caveats:
        - Greedy paths can be far from optimal on large high-treewidth graphs
          (e.g. big tori); there pass a cotengra optimizer as `optimize=`.
    '''
    return 'greedy'


def contract_state(net: qtn.TensorNetwork, check: bool = True) -> qtn.Tensor:
    r'''
    Contract $|\Psi\rangle$ ONCE into a single normalised dense Tensor over the outer
    indices `k0..k_{N-1}`. $O(2^N)$ memory -- for small/
    moderate N only -- but once built, every reduced density matrix is a trivial
    two-tensor trace against it. Re-using this single contraction is dramatically
    faster than re-contracting the doubled network per RDM, so it is the default
    path below the dense cutoff (see entropy.mutual_information_structure).

    For a network with holonomies (check=True) a vanishing state raises
    ValueError instead of normalising round-off noise; see holonomy_network.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.
        check (bool): for a network with holonomies, check that the state does
            not vanish (one extra contraction of its flat counterpart; default
            True). Flat networks are never checked.

    Returns:
        qtn.Tensor: the unit-norm state, one index per outer index of `net`
            (`k0..k{N-1}`), in quimb's index order.

    Raises:
        ValueError: if `net` has open indices other than the node qubits
            `k{i}` (open spin networks are not supported); with check=True, if
            the state of a network with holonomies vanishes.

    Caveats:
        - Memory and time grow as $2^N$ (state plus contraction intermediates;
          16 bytes per amplitude when complex): small/moderate N only.
        - The index order of the returned tensor is not numeric; address axes
          by index name (rho_from_state does) or sort with index_sort_key.
        - A simplified holonomy network cannot be checked: it only warns.
    '''
    _check_closed(net.outer_inds())
    psi = net ^ ...
    norm2 = psi.H @ psi
    if check:
        _check_nonvanishing(net, norm2)
    psi = psi / norm2 ** 0.5
    return psi


def rho_from_state(psi: qtn.Tensor, keep: list[int]) -> np.ndarray:
    '''
    Reduced density matrix of `keep`, traced from a pre-contracted dense state
    tensor `psi` (see contract_state). The bra is `psi.conj()` with only the kept
    legs renamed, so the complementary legs are summed (traced).

    Args:
        psi (qtn.Tensor): dense, normalised state tensor from contract_state,
            with open indices `k0..k{N-1}`.
        keep (list[int]): node indices of the kept subsystem.

    Returns:
        np.ndarray: reduced density matrix, shape `(2**k, 2**k)` for $k$ = `len(keep)`,
            row/col ordered by sorted node index (lowest node = most significant
            qubit); unit trace if `psi` is normalised.

    Raises:
        ValueError: if `psi` has an index other than the node qubits `k{i}`
            (open spin networks are not supported).

    Caveats:
        - The order of `keep` is ignored: positions always follow sorted node
          labels, whatever order the nodes were passed in.
        - Each call costs $O(2^N)$ on the dense state; the result is dense, so
          keep k small.
        - Each call also copies the state into node order. For many RDMs of one
          state, `entropy._rho_fn` does that once (`_sorted_state`) and traces
          each RDM with `_rho_from_sorted`.
    '''
    return _rho_from_sorted(*_sorted_state(psi), keep)


def _sorted_state(psi: qtn.Tensor) -> tuple:
    r'''
    Copy a dense state into node order, for tracing many RDMs from it.

    Args:
        psi (qtn.Tensor): dense state from contract_state, with open indices
            `k0..k{N-1}`.

    Returns:
        tuple: `(S, dims, pos)`. `S` is the state as a flat array, C-ordered over
            the qubit indices in node order; `dims` lists the qubit dimensions
            in that order; `pos` maps a node label to its position in `dims`.

    Raises:
        ValueError: if `psi` has an index other than the node qubits `k{i}`.
    '''
    _check_closed(psi.inds)
    qubits = sorted(psi.inds, key=index_sort_key)
    data = psi.transpose(*qubits).data
    dims = [psi.ind_size(ix) for ix in qubits]
    pos = {int(ix[1:]): i for i, ix in enumerate(qubits)}
    return np.ascontiguousarray(data).reshape(-1), dims, pos


def _rho_from_sorted(S: np.ndarray, dims: list[int], pos: dict,
                     keep: list[int]) -> np.ndarray:
    r'''
    Reduced density matrix of `keep` from a node-ordered state (`_sorted_state`).

    The state is viewed, without copying, as blocks of traced qubits around the
    kept ones, and the traced blocks are summed with one tensordot. This is
    several times faster than contracting the unordered quimb tensor.

    Args:
        S (np.ndarray): flat state from `_sorted_state`.
        dims (list[int]): dimensions from `_sorted_state`.
        pos (dict): node label -> position, from `_sorted_state`.
        keep (list[int]): node labels to keep (order ignored).

    Returns:
        np.ndarray: reduced density matrix, rows ordered by sorted node label
            (lowest = most significant), as rho_from_state.
    '''
    shape, traced, prev = [], [], 0
    for p in sorted(pos[v] for v in keep):
        traced.append(len(shape))
        shape.append(int(np.prod(dims[prev:p], dtype=np.int64)))
        shape.append(dims[p])
        prev = p + 1
    traced.append(len(shape))
    shape.append(int(np.prod(dims[prev:], dtype=np.int64)))
    V = S.reshape(shape)
    rho = np.tensordot(V, V.conj() if np.iscomplexobj(V) else V,
                       axes=(traced, traced))
    d = int(np.prod([dims[pos[v]] for v in keep], dtype=np.int64))
    return rho.reshape(d, d)


def reduce_rho(rho: np.ndarray, keep_positions: list[int],
               n_sites: int = None) -> np.ndarray:
    r'''
    Trace a dense multi-qubit reduced density matrix down to a subset of its
    sites -- a pure array operation, no contraction.

    This is what makes the single-node RDMs free: $\rho_a = \mathrm{Tr}_b\,\rho_{ab}$, so the
    `*_structure` functions contract only the PAIR density matrices and obtain
    every single-node one by tracing a $4\times 4$ matrix.

    Args:
        rho (np.ndarray): density matrix of `n_sites` qubits, shape
            `(2**n, 2**n)`, row/col ordered as in partial_trace / rho_from_state
            (i.e. by sorted node index).
        keep_positions (list[int]): POSITIONS (0-based, within `rho`'s own site
            ordering -- not node labels) of the sites to keep.
        n_sites (int): number of qubits in rho; inferred from its shape if None.

    Returns:
        np.ndarray: reduced density matrix on the kept positions, shape
            `(2**k, 2**k)`, positions in ascending order. Normalisation is
            inherited (the trace is unchanged).

    Caveats:
        - `keep_positions` are positions within `rho`, not node labels: for a
          pair RDM of nodes $(a, b)$, $a < b$, node $a$ is position 0.
        - The order of `keep_positions` is ignored (sorted ascending).
        - If every site is kept, `rho` itself is returned, not a copy.
    '''
    if n_sites is None:
        n_sites = int(round(np.log2(rho.shape[0])))
    keep = sorted(keep_positions)
    if len(keep) == n_sites:
        return rho
    # Row/col letters per site; traced sites share one letter (-> summed).
    row = [chr(ord('a') + i) for i in range(n_sites)]
    col = [chr(ord('A') + i) for i in range(n_sites)]
    for i in range(n_sites):
        if i not in keep:
            col[i] = row[i]
    out = ''.join(row[i] for i in keep) + ''.join(col[i] for i in keep)
    subs = ''.join(row) + ''.join(col) + '->' + out
    reduced = np.einsum(subs, rho.reshape((2,) * (2 * n_sites)))
    d = 2 ** len(keep)
    return reduced.reshape(d, d)


def get_state_tensor(network: qtn.TensorNetwork, normalize: bool = True) -> np.ndarray:
    '''
    Get the dense state vector from the tensor network.

    NOTE: this materialises the full $2^N$ state vector and does NOT scale to large
    N. For entropies/MI use partial_trace / entropy,
    which contract reduced density matrices directly from the network. Kept only
    for small-N inspection and debugging.

    Args:
        network (qtn.TensorNetwork): Tensor network of the spin-network state.
        normalize (bool): Whether to normalize the state vector (and, for a
            network with holonomies, check that it does not vanish). Default True.

    Returns:
        np.ndarray: flat state vector of length $2^N$, qubits ordered by the
            outer index names sorted NUMERICALLY (`k0, k1, ..., k9, k10, ...`;
            see `index_sort_key`), i.e. by node label -- not lexicographically;
            `k0` is the most significant.

    Raises:
        ValueError: if the network has open indices other than the node
            qubits `k{i}`; with normalize=True, if the state of a network with
            holonomies vanishes.

    Caveats:
        - Memory $O(2^N)$; small N only.
        - With normalize=False no vanishing check runs.
        - The vector depends on the slot assignment: it matches a circuit's
          state only for a network built with that circuit's `spec["pairs"]`.
    '''
    _check_closed(network.outer_inds())
    nodes = sorted(network.outer_inds(), key=index_sort_key)
    state = (network ^ ...).to_dense(nodes)
    if normalize:
        dot = (state.conj() * state).sum()
        _check_nonvanishing(network, dot)
        state = state / np.sqrt(np.real(dot))
    return state


def _doubled_network(net: qtn.TensorNetwork, keep: list[int]) -> tuple:
    r'''
    The ket-bra network whose contraction is the RDM of `keep` (see
    partial_trace, which uses it, as does the cost estimate of
    `entropy._rho_fn`; both must see the same network for a contraction path
    to be reusable).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.
        keep (list[int]): kept node indices.

    Returns:
        tuple: `(tn, row, col)`: the doubled network and its open row and
            column indices; the output indices are `row + col`.

    Raises:
        ValueError: if `net` has open indices other than the node qubits
            `k{i}` (open spin networks are not supported).
    '''
    _check_closed(net.outer_inds())
    keep = sorted(keep)
    bra = net.conj()
    # Rename the bra's inner bonds so its internal structure does not contract
    # against the ket's; only shared *outer* (traced) legs remain to be summed.
    bra = bra.reindex({ix: ix + '_b' for ix in net.inner_inds()})
    # Kept legs get a distinct open index on the bra; traced legs keep the shared name.
    bra = bra.reindex({f'k{i}': f'k{i}_b' for i in keep})
    row = [f'k{i}' for i in keep]
    col = [f'k{i}_b' for i in keep]
    return net & bra, row, col


def partial_trace(net: qtn.TensorNetwork, keep: list[int], optimize=None,
                  ask_before_contract: bool = False, progbar: bool = False,
                  check: bool = True) -> np.ndarray:
    r'''
    Reduced density matrix of the kept subsystems, contracted DIRECTLY from the
    network $|\Psi\rangle$ -- the full $2^N$ state vector is never built. The cost is set by
    the contraction width (treewidth) of the doubled network, not by $2^N$, so this
    reaches large N on low-treewidth graphs (rings, tori, the symmetric families).

    The ket and bra share the index name of every *traced* node, which contracts
    (traces) it; kept-node indices stay open (the bra copy is renamed). All inner
    bonds of the bra are renamed first, so only the traced physical legs connect.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ with outer indices `k0..k_{N-1}`.
        keep (list[int]): node indices whose intertwiner (qubit) index is kept.
        optimize (str, cotengra optimizer or path): contraction path
            (default: get_path_optimizer()); an explicit path (a sequence of
            index pairs, e.g. `tree.get_path()` of a tree for the same
            network) is used as given.
        ask_before_contract (bool): print the contraction tree
            (`tree.describe(info='full')`) and wait for Enter before
            contracting (default False).
        progbar (bool): print status messages and show cotengra's progress bar
            during the contraction (default False).
        check (bool): for a network with holonomies, raise ValueError if the
            state vanishes (one extra contraction of its flat counterpart;
            default True). Flat networks are never checked.

    Returns:
        np.ndarray: reduced density matrix, un-normalised (trace = $\langle\Psi|\Psi\rangle$),
            shape `(2**m, 2**m)` with $m$ = `len(keep)`; rows ordered by sorted
            node index (lowest = most significant).

    Raises:
        ValueError: if `net` has open indices other than the node qubits
            `k{i}` (open spin networks are not supported); with check=True, if
            the state of a network with holonomies vanishes.

    Caveats:
        - The result is NOT normalised: divide by its trace (entropy_from_rho
          does) before using it as a state.
        - With check=True every call on a holonomy network does one extra
          contraction; when computing many RDMs, check once and then pass
          check=False (as entropy._rho_fn does). A simplified holonomy
          network cannot be checked: it only warns.
        - ask_before_contract blocks on input(): do not use it non-interactively.
        - The order of `keep` is ignored.
        - Cost is exponential in the contraction width of the doubled network,
          not in N: cheap on rings and tori, not on high-treewidth graphs.
    '''
    if optimize is None:
        optimize = get_path_optimizer()
    tn, row, col = _doubled_network(net, keep)
    out = tuple(row) + tuple(col)

    if progbar:
        print(f"Optimizing contraction tree...")
    tree = tn.contraction_tree(optimize=optimize, output_inds=out)
    if ask_before_contract:
        print(f"Contraction tree: {tree.describe(info='full')}")
        # tree.plot_contractions()
        input("Press Enter to start contraction...")
    if progbar:
        print(f"Contracting reduced density matrix of {keep} nodes...")
    data = tree.contract(tn.arrays, progbar=progbar)
    # return data
    rho = qtn.Tensor(data, inds=out)

    # rho = (net & bra).contract(optimize=optimize, output_inds=row + col)
    rho = rho.to_dense(row, col)
    if check:
        _check_nonvanishing(net, np.trace(rho), optimize=optimize)
    return rho
