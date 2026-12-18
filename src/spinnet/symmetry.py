r"""
Graph-symmetry tools (via nauty) and the symmetry-reduced MI computation.

The reduction is the algorithmic form of automorphism covariance: reduced
states on automorphism-equivalent subsets are unitarily equivalent, so every
entropy is constant on orbits of $\mathrm{Aut}(G)$ -- contract ONE representative reduced
density matrix per orbit and broadcast. Exact, not approximate; identical
values to the plain scan.
"""

import warnings

import networkx as nx
import pynauty
import quimb.tensor as qtn

from .entropy import _rho_fn, _site_entropy, entropy_from_rho
from .network import _has_holonomies, adjacent_pairs, flat_network, is_simple


def _warn_if_holonomies(net: qtn.TensorNetwork) -> None:
    r'''
    Warn when a symmetry-reduced function gets a network with holonomies.

    The reduction takes the automorphisms of the bare graph, under which the
    flat state is covariant. With holonomies it is valid only if the holonomy
    assignment is invariant under $\mathrm{Aut}(G)$ up to gauge, which is not the case in
    general, not even for the same holonomy on every link.

    Every symmetry-reduced entry point (here, in `entanglement` and in `rdms`)
    calls this; a new symmetric path must call it too.

    Args:
        net (qtn.TensorNetwork): the network passed to the symmetric function.
            It counts as carrying holonomies if a link tensor is tagged with
            `network.HOLONOMY_TAG` (see `network._has_holonomies`).

    Caveats:
        - It only warns (UserWarning, `stacklevel=3`, i.e. attributed to the
          caller of the symmetric function); the computation still proceeds.
        - Example of a wrong result: $K_5$ with $h = e^{-0.7i\sigma_x}$ on every link
          has MI 0.2049 on the 5-cycle and 0.1218 elsewhere; the symmetric path
          gives 0.2049 everywhere.
    '''
    if _has_holonomies(net):
        warnings.warn(
            "symmetry reduction uses the automorphisms of the bare graph and is "
            "valid for the flat state; this network carries holonomies, so the "
            "result is correct only if they are invariant under Aut(G) up to "
            "gauge. Use the plain (non-symmetric) functions for it.",
            UserWarning, stacklevel=3)


def _subdivision(G: nx.Graph, nodes: list) -> pynauty.Graph:
    r'''
    Coloured simple graph whose automorphisms are those of the multigraph G.

    Every link (including each parallel link and each self-loop) becomes an
    extra vertex of a second colour, adjacent to the link's endpoints (to its
    single endpoint for a self-loop). An automorphism of this graph restricted
    to the original vertices is an automorphism of G, and every automorphism of
    G (including any permutation of parallel links and of loops at a node)
    lifts to one. Original vertices are $0,\dots,N-1$ in the order of `nodes`, link
    vertices $N, N+1, \dots$

    Args:
        G (nx.Graph or nx.MultiGraph): the graph; every link yielded by
            `G.edges()` (each parallel link and each self-loop separately)
            becomes one link vertex, in that order.
        nodes (list): all nodes of G; `nodes[i]` becomes nauty vertex i.

    Returns:
        pynauty.Graph: simple graph on N + (number of links) vertices with two
            colour classes (nodes, links); a single class if G has no links.

    Caveats:
        - Restrict nauty's generators and orbits to the first N entries to get
          node data (`_autgrp`); entries N, N+1, ... refer to links.
    '''
    idx = {v: i for i, v in enumerate(nodes)}
    N = len(nodes)
    adj = {i: set() for i in range(N)}
    links = list(G.edges())
    for k, e in enumerate(links):
        w = N + k
        adj[w] = {idx[e[0]], idx[e[1]]}
        adj[idx[e[0]]].add(w)
        adj[idx[e[1]]].add(w)
    colouring = [set(range(N)), set(range(N, N + len(links)))] if links else [set(range(N))]
    return pynauty.Graph(N + len(links), adjacency_dict={k: sorted(v) for k, v in adj.items()},
                         vertex_coloring=colouring)


def _autgrp(G: nx.Graph):
    r'''
    nauty automorphism data of G (nodes assumed labelled $0,\dots,N-1$):
    `(generators, node_orbits)` with `generators` a list of permutations
    (`gen[i]` = image of node i) and `node_orbits[v]` = canonical orbit rep of v.

    Simple graphs are passed to nauty directly; graphs with parallel links or
    self-loops go through the coloured subdivision graph (`_subdivision`),
    whose generators and orbits are restricted to the original nodes.

    Args:
        G (nx.Graph or nx.MultiGraph): graph with nodes labelled $0,\dots,N-1$.

    Returns:
        tuple[list[list[int]], list[int]]: `(generators, node_orbits)`.
            `generators` is a generating set of $\mathrm{Aut}(G)$, each a list of length $N$
            with `gen[i]` the image of node i; `node_orbits[v]` is nauty's orbit
            label of v (the least-numbered node of its orbit).

    Caveats:
        - Nodes must be labelled $0,\dots,N-1$: the simple-graph path uses the labels
          as nauty vertex numbers directly.
        - Automorphisms of the bare graph only; holonomies and the leg-slot
          wiring are ignored.
    '''
    N = G.number_of_nodes()
    if is_simple(G):
        adj = {v: list(G.neighbors(v)) for v in range(N)}
        g = pynauty.Graph(N, adjacency_dict=adj)
        autgrp = pynauty.autgrp(g)
        return autgrp[0], autgrp[3]
    autgrp = pynauty.autgrp(_subdivision(G, list(range(N))))
    generators = [list(gen[:N]) for gen in autgrp[0]]
    return generators, list(autgrp[3][:N])


def is_vertex_transitive(G: nx.Graph) -> bool:
    r"""
    Check if G is vertex-transitive using pynauty (multigraphs allowed).

    Graphs with parallel links or self-loops go through the coloured
    subdivision graph (`_subdivision`), so automorphisms respect link
    multiplicities and loops; simple graphs are passed to nauty directly.
    Node labels are arbitrary (they are mapped to $0,\dots,N-1$ internally).

    Args:
        G (nx.Graph or nx.MultiGraph): the graph.

    Returns:
        bool: True iff $\mathrm{Aut}(G)$ has a single orbit on the nodes.
    """
    n = G.number_of_nodes()
    if not is_simple(G):
        orbits = pynauty.autgrp(_subdivision(G, list(G.nodes())))[3][:n]
        return len(set(orbits)) == 1
    nodes = list(G.nodes())
    node_to_int = {v: i for i, v in enumerate(nodes)}

    adj = {node_to_int[v]: [node_to_int[u] for u in G.neighbors(v)]
           for v in nodes}
    g = pynauty.Graph(n, adjacency_dict=adj)
    orbits = pynauty.autgrp(g)[3]

    return len(set(orbits)) == 1


def is_edge_transitive(G: nx.Graph) -> bool:
    r"""
    Check if G is edge-transitive using pynauty.

    For a multigraph every link counts as an edge (parallel links and
    self-loops separately): G is edge-transitive iff the automorphism group
    acts transitively on its links. A multigraph goes through the coloured
    subdivision graph (`_subdivision`); a simple graph is tested via
    vertex-transitivity of its line graph.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph (node labels arbitrary).

    Returns:
        bool: True iff $\mathrm{Aut}(G)$ acts transitively on the links of G (False for
            a graph without links).
    """
    if not is_simple(G):
        n = G.number_of_nodes()
        orbits = pynauty.autgrp(_subdivision(G, list(G.nodes())))[3][n:]
        return len(set(orbits)) <= 1
    # Convert to line graph - edges become vertices
    L = nx.line_graph(G)

    # Relabel line graph vertices to integers
    edge_to_int = {e: i for i, e in enumerate(L.nodes())}
    L_relabeled = nx.relabel_nodes(L, edge_to_int)

    # Get automorphism orbits of line graph
    n = L_relabeled.number_of_nodes()
    adj = {i: list(L_relabeled.neighbors(i)) for i in range(n)}
    g = pynauty.Graph(n, adjacency_dict=adj)
    orbits = pynauty.autgrp(g)[3]

    # Edge-transitive iff line graph is vertex-transitive
    return len(set(orbits)) == 1


def pair_orbit_reps(pairs: list[tuple[int, int]],
                    generators: list[list[int]]) -> dict[tuple[int, int], tuple[int, int]]:
    r'''
    Partition `pairs` (canonical, i.e. each $(a, b)$ with $a \le b$) into orbits under
    the permutation group generated by `generators`, via union-find. A generator
    $g$ (a list with `g[i]` = image of node i) sends pair $(a, b)$ to $(g(a), g(b))$.
    Automorphisms preserve adjacency, so edges map to edges and non-edges to
    non-edges -- the orbit closure stays inside `pairs`.

    The representative of an orbit is its lexicographically SMALLEST pair, so
    the result does not depend on the order of `pairs` or of the generators
    (nauty may return different generating sets for isomorphic inputs).

    Args:
        pairs (list[tuple[int, int]]): canonical node pairs ($a \le b$), e.g. the
            canonicalised `network.adjacent_pairs(G, full)`.
        generators (list[list[int]]): generating permutations of the group,
            `gen[i]` = image of node i (as returned by `_autgrp`).

    Returns:
        dict[tuple[int, int], tuple[int, int]]: maps each pair to its orbit
            representative (the lexicographically smallest pair of the orbit).

    Caveats:
        - Pairs must be canonical ($a \le b$): images are canonicalised before the
          lookup, so a non-canonical pair is never matched as an image and its
          orbit may come out split.
        - `pairs` should be a union of orbits; images outside `pairs` are
          ignored, so for a non-closed set the orbits can come out too fine.
    '''
    parent = {p: p for p in pairs}

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:        # path compression
            parent[x], x = root, parent[x]
        return root

    for gen in generators:
        for (a, b) in pairs:
            c, d = gen[a], gen[b]
            q = (c, d) if c <= d else (d, c)
            if q in parent:
                ra, rq = find((a, b)), find(q)
                if ra != rq:
                    parent[ra] = rq
    smallest: dict[tuple[int, int], tuple[int, int]] = {}
    for p in pairs:
        r = find(p)
        if r not in smallest or p < smallest[r]:
            smallest[r] = p
    return {p: smallest[find(p)] for p in pairs}


def mutual_information_structure_symmetric(net: qtn.TensorNetwork, G: nx.Graph,
                                           full: bool = False, optimize=None,
                                           dense_max_n: int | str = "auto", ask_before_contract: bool = False, progbar: bool = False) -> dict[tuple[int, int], float]:
    r'''
    Symmetry-reduced exact MI: identical result to
    `entropy.mutual_information_structure`, but uses $\mathrm{Aut}(G)$ to contract only ONE
    representative reduced density matrix per pair-orbit, i.e. $O(\#\text{pair orbits})$
    contractions instead of one per probed pair. For the edges (`full=False`)
    that is one contraction per edge orbit, so a single contraction on any
    edge-transitive graph, vertex-transitive or not: the endpoints of the
    representative edge reach every node orbit.

    The single-node states are never contracted separately: $\rho_a = \mathrm{Tr}_b\,\rho_{ab}$
    for any computed pair $(a, b)$, and every node orbit is hit that way, since
    each node lies on some edge and edges map to edges under $\mathrm{Aut}(G)$. Only a
    node on no probed pair (an isolated node) gets its own RDM.

    Falls back gracefully to the full scan when $\mathrm{Aut}(G)$ is trivial (every node/
    pair is its own orbit), giving the same numbers, just without the speedup.

    Assumes nodes are labelled $0,\dots,N-1$ (as elsewhere in this package).

    Valid for the flat state (trivial holonomies): for a network with
    holonomies it warns, and the plain `mutual_information_structure` should
    be used (see network.holonomy_network).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): probed graph (its automorphisms drive
            the reduction; for a multigraph they must preserve the number of
            links between every pair and the loops at every node).
        full (bool): if True, MI over all node pairs; else every pair of
            distinct adjacent nodes, once (see network.adjacent_pairs).
            Default False.
        optimize (str or cotengra optimizer): contraction path for the
            network path (default None: get_path_optimizer(), i.e. 'greedy').
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction tree and wait for
            Enter before each RDM contraction (network path only). Default False.
        progbar (bool): print progress and show a contraction progress bar
            (network path only). Default False.

    Returns:
        dict[tuple[int, int], float]: pair -> mutual information in bits, with
            the same keys (pairs as `network.adjacent_pairs` yields them) and
            values as `mutual_information_structure` (agreeing to $10^{-10}$).

    Raises:
        ValueError: (from `entropy._rho_fn`) if `net` carries holonomies and
            its state vanishes.

    Caveats:
        - Valid for the flat state only: automorphisms come from the bare graph.
          With holonomies it warns (`_warn_if_holonomies`) and is wrong in
          general, even for a uniform holonomy ($K_5$, $h = e^{-0.7i\sigma_x}$).
        - `net` must be the state on G itself: $\mathrm{Aut}(G)$ is assumed to be a
          symmetry of `net`, which is never checked.
        - Graphs with parallel links or self-loops go through nauty on a
          coloured subdivision graph (`_subdivision`).
    '''
    _warn_if_holonomies(net)
    N = G.number_of_nodes()

    # Automorphism generators and node orbits of the PROBED graph G.
    generators, node_orbits = _autgrp(G)

    probed = adjacent_pairs(G, full=full)

    def canon(e):
        a, b = e
        return (a, b) if a <= b else (b, a)

    # Pair entropies: contract one representative RDM per pair-orbit and
    # broadcast. Each such RDM also yields both of its single-node entropies
    # (by tracing), which are broadcast over their node orbits.
    edges_canon = [canon(e) for e in probed]
    orbit_rep = pair_orbit_reps(edges_canon, generators)
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar,
                  subsets=sorted(set(orbit_rep.values())))
    ent1_rep = {}
    ent2_rep = {}
    ent2 = {}
    for c in edges_canon:
        r = orbit_rep[c]
        if r not in ent2_rep:
            rho_ab = rho(list(r))
            ent2_rep[r] = entropy_from_rho(rho_ab)
            for pos, o in enumerate((node_orbits[r[0]], node_orbits[r[1]])):
                if o not in ent1_rep:
                    ent1_rep[o] = _site_entropy(rho_ab, pos)
        ent2[c] = ent2_rep[r]

    # Single-node entropies: every node orbit is normally covered above; a node
    # orbit touching no pair (isolated nodes only) falls back to its own RDM.
    ent1 = {}
    for v in range(N):
        o = node_orbits[v]
        if o not in ent1_rep:
            ent1_rep[o] = entropy_from_rho(rho([o]))
        ent1[v] = ent1_rep[o]

    mi = dict()
    for e in probed:
        mi[e] = ent1[e[0]] + ent1[e[1]] - ent2[canon(e)]
    return mi


def mi_from_graph_symmetric(G: nx.Graph, full: bool = False, optimize=None,
                            dense_max_n: int | str = "auto", ask_before_contract: bool = False, progbar: bool = False,
                            simplify: bool = False) -> dict[tuple[int, int], float]:
    r'''
    Symmetry-reduced counterpart of `entropy.mi_from_graph`: same result, but
    exploits $\mathrm{Aut}(G)$ to contract one representative per orbit (see
    `mutual_information_structure_symmetric`). Big win on symmetric families.

    Builds the FLAT state ($j=\tfrac12$, trivial holonomy) with
    `network.flat_network`, so the symmetry reduction is always valid here.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            $0,\dots,N-1$; parallel links and self-loops are allowed.
        full (bool): if True, MI for all node pairs; else for every pair of
            distinct adjacent nodes, once. Default False.
        optimize (str or cotengra optimizer): contraction path for the
            network path (default None: get_path_optimizer()).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction tree and wait for
            Enter before each RDM contraction (network path only).
        progbar (bool): print progress / show a progress bar (network path only).
        simplify (bool): simplify the tensor network after building it
            (passed to `network.flat_network`). Default False.

    Returns:
        dict[tuple[int, int], float]: pair -> mutual information (bits), same
            keys and values as `entropy.mi_from_graph`.

    Raises:
        ValueError: (from `network.check_four_valent`) if G is not 4-valent or
            its nodes are not labelled $0,\dots,N-1$.
    '''
    net = flat_network(G, simplify=simplify)
    return mutual_information_structure_symmetric(net, G, full=full,
                                                  optimize=optimize,
                                                  dense_max_n=dense_max_n,
                                                  ask_before_contract=ask_before_contract,
                                                  progbar=progbar)
