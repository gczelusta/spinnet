"""
Graph-symmetry tools (via nauty) and the symmetry-reduced MI computation.

The reduction is the algorithmic form of automorphism covariance: reduced
states on automorphism-equivalent subsets are unitarily equivalent, so every
entropy is constant on orbits of Aut(G) -- contract ONE representative reduced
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
    '''
    Warn when a symmetry-reduced function gets a network with holonomies.

    The reduction takes the automorphisms of the bare graph, under which the
    flat state is covariant. With holonomies it is valid only if the holonomy
    assignment is invariant under Aut(G) up to gauge, which is not the case in
    general, not even for the same holonomy on every link.
    '''
    if _has_holonomies(net):
        warnings.warn(
            "symmetry reduction uses the automorphisms of the bare graph and is "
            "valid for the flat state; this network carries holonomies, so the "
            "result is correct only if they are invariant under Aut(G) up to "
            "gauge. Use the plain (non-symmetric) functions for it.",
            UserWarning, stacklevel=3)


def _subdivision(G: nx.Graph, nodes: list) -> pynauty.Graph:
    '''
    Coloured simple graph whose automorphisms are those of the multigraph G.

    Every link (including each parallel link and each self-loop) becomes an
    extra vertex of a second colour, adjacent to the link's endpoints (to its
    single endpoint for a self-loop). An automorphism of this graph restricted
    to the original vertices is an automorphism of G, and every automorphism of
    G (including any permutation of parallel links and of loops at a node)
    lifts to one. Original vertices are 0..N-1 in the order of `nodes`, link
    vertices N, N+1, ...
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
    '''
    nauty automorphism data of G (nodes assumed labelled 0..N-1):
    (generators, node_orbits) with generators a list of permutations
    (gen[i] = image of node i) and node_orbits[v] = canonical orbit rep of v.

    Simple graphs are passed to nauty directly; graphs with parallel links or
    self-loops go through the coloured subdivision graph (`_subdivision`),
    whose generators and orbits are restricted to the original nodes.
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
    """Check if G is vertex-transitive using pynauty (multigraphs allowed)."""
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
    """
    Check if G is edge-transitive using pynauty.

    For a multigraph every link counts as an edge (parallel links and
    self-loops separately): G is edge-transitive iff the automorphism group
    acts transitively on its links.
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
    '''
    Partition `pairs` (canonical, i.e. each (a, b) with a <= b) into orbits under
    the permutation group generated by `generators`, via union-find. A generator
    g (a list with g[i] = image of node i) sends pair (a, b) to (g[a], g[b]).
    Automorphisms preserve adjacency, so edges map to edges and non-edges to
    non-edges -- the orbit closure stays inside `pairs`.

    The representative of an orbit is its lexicographically SMALLEST pair, so
    the result does not depend on the order of `pairs` or of the generators
    (nauty may return different generating sets for isomorphic inputs).

    Returns:
        dict mapping each pair to its orbit representative (the smallest pair
        of the orbit).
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
                                           dense_max_n: int = 27, ask_before_contract: bool = False, progbar: bool = False) -> dict[tuple[int, int], float]:
    '''
    Symmetry-reduced exact MI: identical result to
    `entropy.mutual_information_structure`, but uses Aut(G) to contract only ONE
    representative reduced density matrix per pair-orbit, i.e. O(#pair orbits)
    contractions instead of O(N) + O(E). On vertex-/edge-transitive graphs the
    number of orbits is O(1), so the cost per graph collapses to a single
    contraction.

    The single-node states are never contracted separately: rho_a = Tr_b rho_ab
    for any computed pair (a, b), and every node orbit is hit that way, since
    each node lies on some edge and edges map to edges under Aut(G).

    Falls back gracefully to the full scan when Aut(G) is trivial (every node/
    pair is its own orbit), giving the same numbers, just without the speedup.

    Assumes nodes are labelled 0..N-1 (as elsewhere in this package).

    Valid for the flat state (trivial holonomies): for a network with
    holonomies it warns, and the plain `mutual_information_structure` should
    be used (see network.holonomy_network).

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): probed graph (its automorphisms drive
            the reduction; for a multigraph they must preserve the number of
            links between every pair and the loops at every node).
        full (bool): if True, MI over all node pairs; else every pair of
            distinct adjacent nodes, once (see network.adjacent_pairs).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).
        dense_max_n (int): see entropy.mutual_information_structure.
    Returns:
        dict[tuple[int, int], float]: same keys/values as
        mutual_information_structure.
    '''
    _warn_if_holonomies(net)
    N = G.number_of_nodes()
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)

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
                            dense_max_n: int = 27, ask_before_contract: bool = False, progbar: bool = False,
                            simplify: bool = False) -> dict[tuple[int, int], float]:
    '''
    Symmetry-reduced counterpart of `entropy.mi_from_graph`: same result, but
    exploits Aut(G) to contract one representative per orbit (see
    `mutual_information_structure_symmetric`). Big win on symmetric families.
    '''
    net = flat_network(G, simplify=simplify)
    return mutual_information_structure_symmetric(net, G, full=full,
                                                  optimize=optimize,
                                                  dense_max_n=dense_max_n,
                                                  ask_before_contract=ask_before_contract,
                                                  progbar=progbar)
