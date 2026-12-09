r"""
Named 4-regular graphs: ready-made spin-network graphs.

Every constructor returns a closed, 4-valent graph with nodes labelled
``0..N-1``, so it can be passed straight to any spinnet function
(`flat_network`, `mi_from_graph`, ...). The edge order of each graph is part of
its definition: it fixes the slot wiring (`network.edges_to_pairs`) and hence
each node's qubit basis up to a local unitary. MI, concurrence and the
geometric invariants do not depend on it; state vectors and slot-specific
geometry do. The constructors are therefore fixed and must not be reordered.

Families:

- `k5` -- the complete graph $K_5$ (boundary of the 4-simplex; the unique
  4-regular graph on 5 nodes).
- `octahedron` -- the octahedral graph ($N = 6$).
- `k44` -- the complete bipartite graph $K_{4,4}$ ($N = 8$).
- `wreath` -- $W(n,2) = \mathrm{Ci}_{2n}(1, n-1)$: a cycle $C_n$ with every node doubled
  into a pair of non-adjacent twins.
- `torus` -- $T_{n,m} = C_n \times C_m$, a periodic square grid.
- `ring` / `circulant` -- circulant graphs $\mathrm{Ci}_n(a, b)$; `ring(n)` = $\mathrm{Ci}_n(1, 2)$.
- `folkman` -- the Folkman graph ($N = 20$), the smallest semisymmetric graph:
  edge-transitive but not vertex-transitive.
- `doyle_holt` -- the Doyle--Holt graph ($N = 27$), the smallest half-transitive
  graph: vertex- and edge-transitive but not arc-transitive.
- `graph_14_2` -- the (14,2) graph of the census: $N = 14$, vanishing edge MI,
  not edge-transitive.
- `dipole` -- two nodes joined by four parallel links (an `nx.MultiGraph`).

`named_graph` looks a graph up by name ("K5", "K4,4", "Folkman", "Doyle-Holt",
"W(6,2)", "T(4,4)", "Ci10(1,2)", ...) and `standard_graphs` returns the
reference collection used in the correlation surveys.
"""

import re

import networkx as nx

from .network import check_four_valent

__all__ = [
    "k5", "octahedron", "k44", "wreath", "torus", "circulant", "ring",
    "folkman", "doyle_holt", "graph_14_2", "dipole",
    "named_graph", "graph_names", "standard_graphs",
]

# graph6 strings of graphs without a simple constructor.
_GRAPH6 = {
    "folkman": "Ss`_GH_?G@K??@?@BW?ooE?oBW?EE??u?",
    "graph_14_2": "M???FbgxFCBoF_F_?",
}


def _checked(G: nx.Graph) -> nx.Graph:
    check_four_valent(G)
    return G


def k5() -> nx.Graph:
    '''
    The complete graph $K_5$ ($N = 5$).

    The unique 4-regular graph on five nodes: the boundary of the 4-simplex.
    Vertex-, edge- and arc-transitive; the flat state has edge MI 0.122613 bits.

    Returns:
        nx.Graph: ``nx.complete_graph(5)``.
    '''
    return nx.complete_graph(5)


def octahedron() -> nx.Graph:
    r'''
    The octahedral graph ($N = 6$), i.e. $K_{2,2,2} = \mathrm{Ci}_6(1, 2) = W(3,2)$.

    Labelled as ``nx.octahedral_graph()`` (the labelling used by the CPC test
    run); `circulant(6, (1, 2))` is the same graph with a different labelling.

    Returns:
        nx.Graph: ``nx.octahedral_graph()``.
    '''
    return nx.octahedral_graph()


def k44() -> nx.Graph:
    '''
    The complete bipartite graph $K_{4,4}$ ($N = 8$).

    Nodes 0..3 form one side and 4..7 the other. The flat state has zero MI on
    every edge.

    Returns:
        nx.Graph: ``nx.complete_bipartite_graph(4, 4)``.
    '''
    return nx.complete_bipartite_graph(4, 4)


def wreath(n: int) -> nx.Graph:
    r'''
    The wreath graph $W(n,2) = \mathrm{Ci}_{2n}(1, n-1)$ on $2n$ nodes.

    It is the cycle $C_n$ with every node doubled (lexicographic product
    $C_n[N_2]$): nodes $i$ and $i+n$ are non-adjacent twins of site $i \bmod n$,
    and each is joined to both twins of the two neighbouring sites. $W(3,2)$ is the
    octahedron (with the labelling of `circulant(6, (1, 2))`).

    Args:
        n (int): number of sites of the underlying cycle, $n \ge 3$.

    Returns:
        nx.Graph: ``nx.circulant_graph(2 * n, [1, n - 1])``.

    Raises:
        ValueError: if $n < 3$.
    '''
    if n < 3:
        raise ValueError(f"W(n,2) needs n >= 3, got n={n}")
    return _checked(nx.circulant_graph(2 * n, [1, n - 1]))


def torus(n: int, m: int = None) -> nx.Graph:
    r'''
    The torus grid $T_{n,m} = C_n \times C_m$ ($nm$ nodes).

    A square grid with periodic boundary conditions in both directions: a
    discretisation of the two-torus. Node $(i, j)$ gets the label ``i * m + j``.

    Args:
        n (int): length of the first cycle, $n \ge 3$.
        m (int): length of the second cycle, $m \ge 3$. Default: $m = n$.

    Returns:
        nx.Graph: the Cartesian product of two cycles, relabelled to 0..nm-1.

    Raises:
        ValueError: if $n < 3$ or $m < 3$ (the grid would not be simple and 4-regular).
    '''
    m = n if m is None else m
    if n < 3 or m < 3:
        raise ValueError(f"T(n,m) needs n, m >= 3, got n={n}, m={m}")
    G = nx.cartesian_product(nx.cycle_graph(n), nx.cycle_graph(m))
    return _checked(nx.convert_node_labels_to_integers(G, ordering="sorted"))


def circulant(n: int, jumps=(1, 2)) -> nx.Graph:
    r'''
    The circulant graph $\mathrm{Ci}_n(a, b)$: node $i$ is joined to $i \pm a$ and
    $i \pm b \pmod n$.

    Args:
        n (int): number of nodes.
        jumps (tuple[int, int]): the two jumps $(a, b)$. Default (1, 2).

    Returns:
        nx.Graph: ``nx.circulant_graph(n, list(jumps))``.

    Raises:
        ValueError: if the jumps do not give a 4-regular simple graph (they must
            be two distinct values with $0 < a, b < n/2$ up to sign mod $n$).
    '''
    G = nx.circulant_graph(n, list(jumps))
    if any(d != 4 for _, d in G.degree()):
        raise ValueError(f"Ci_{n}{tuple(jumps)} is not 4-regular; "
                         "choose two distinct jumps with 0 < a, b < n/2")
    return _checked(G)


def ring(n: int) -> nx.Graph:
    r'''
    The ring $\mathrm{Ci}_n(1, 2)$: a cycle with next-nearest-neighbour links.

    $\mathrm{Ci}_5(1, 2)$ is $K_5$ and $\mathrm{Ci}_6(1, 2)$ the octahedron.

    Args:
        n (int): number of nodes, $n \ge 5$.

    Returns:
        nx.Graph: ``nx.circulant_graph(n, [1, 2])``.
    '''
    return circulant(n, (1, 2))


def folkman() -> nx.Graph:
    r'''
    The Folkman graph ($N = 20$).

    The smallest semisymmetric graph: regular and edge-transitive but not
    vertex-transitive (Folkman 1967). It is the subdivided double of $K_5$: ten
    "edge nodes" (the edges of $K_5$) and ten "vertex nodes" (two twin copies of
    each $K_5$ vertex), every edge node joined to both copies of its two
    endpoints. Bipartite, $|\mathrm{Aut}| = 3840$, two node orbits.

    Returns:
        nx.Graph: the graph6 labelling used by the CPC test run and the paper.
    '''
    return nx.from_graph6_bytes(_GRAPH6["folkman"].encode())


def doyle_holt() -> nx.Graph:
    r'''
    The Doyle--Holt graph ($N = 27$).

    The smallest half-transitive graph: vertex- and edge-transitive but not
    arc-transitive (Doyle 1976, Holt 1981), the first of the infinite 4-regular
    family of Alspach, Marusic and Nowitz (1994). $|\mathrm{Aut}| = 54$, girth 5,
    diameter 3.

    Built on $\mathbb{Z}_9 \times \mathbb{Z}_3$: node $(x, y)$, labelled
    ``3 * x + y``, is joined to $(4x + 1, y + 1)$ and $(4x - 1, y + 1)$.

    Note:
        With $N = 27$ its high treewidth makes the default greedy contraction
        path of a pair RDM need tens of GiB. Pass a cotengra optimizer through
        ``optimize=`` (see ``examples/example_cotengra.py``) or use the dense
        path on a machine with enough memory.

    Returns:
        nx.Graph: the Doyle--Holt graph, nodes 0..26.
    '''
    G = nx.Graph()
    G.add_nodes_from(range(27))
    for v in range(27):
        x, y = divmod(v, 3)
        for s in (1, -1):
            G.add_edge(v, 3 * ((4 * x + s) % 9) + (y + 1) % 3)
    return _checked(G)


def graph_14_2() -> nx.Graph:
    '''
    The (14,2) graph ($N = 14$).

    Named after its place in the census of 4-regular graphs: a graph whose flat
    state has vanishing MI on every edge without being edge-transitive.

    Returns:
        nx.Graph: the graph6 labelling used by the CPC test run and the paper.
    '''
    return nx.from_graph6_bytes(_GRAPH6["graph_14_2"].encode())


def dipole() -> nx.MultiGraph:
    '''
    The dipole graph: two nodes joined by four parallel links ($N = 2$).

    The smallest closed 4-valent graph without self-loops, used in LQG
    cosmology. It is a multigraph, so not every function accepts it (circuits
    reject self-loops, not parallel links).

    Returns:
        nx.MultiGraph: nodes 0 and 1, links keyed 0..3.
    '''
    G = nx.MultiGraph()
    G.add_edges_from([(0, 1)] * 4)
    return _checked(G)


_FIXED = {
    "k5": k5,
    "octahedron": octahedron,
    "k44": k44,
    "folkman": folkman,
    "doyleholt": doyle_holt,
    "graph142": graph_14_2,
    "dipole": dipole,
}

_ALIASES = {
    "complete5": "k5", "4simplex": "k5",
    "octahedral": "octahedron", "k222": "octahedron", "k2,2,2": "octahedron",
    "k4,4": "k44",
    "holt": "doyleholt",
    "(14,2)": "graph142",
}

_W = re.compile(r"^w\(?(\d+)(?:,2)?\)?$")
_T = re.compile(r"^t\(?(\d+)(?:,(\d+))?\)?$")
_CI = re.compile(r"^ci(\d+)\((\d+),(\d+)\)$")


def _normalise(name: str) -> str:
    '''Lower case without spaces, hyphens, underscores, braces and ``$``.'''
    return re.sub(r"[\s\-_{}$]", "", name.lower())


def named_graph(name: str) -> nx.Graph:
    '''
    Look up a graph by name.

    Case, spaces, hyphens, underscores, braces and ``$`` are ignored, so
    LaTeX-style names such as ``"$K_{4,4}$"`` or ``"T_{5,5}"`` work too.
    Accepted names:

    - fixed graphs: ``"K5"``, ``"octahedron"``, ``"K44"`` / ``"K4,4"``,
      ``"Folkman"``, ``"Doyle-Holt"`` / ``"Holt"``, ``"graph_14_2"`` /
      ``"(14,2)"``, ``"dipole"``;
    - families: ``"W(n,2)"`` or ``"W(n)"`` (`wreath`), ``"T(n,m)"`` or
      ``"T(n)"`` (`torus`), ``"Ci_n(a,b)"`` (`circulant`).

    Every key of `standard_graphs` is accepted and gives the same graph.

    Args:
        name (str): the graph's name.

    Returns:
        nx.Graph or nx.MultiGraph: the graph, nodes labelled 0..N-1.

    Raises:
        KeyError: if the name is not recognised.
        ValueError: if a family's parameters are invalid (e.g. ``"W(2,2)"``).
    '''
    s = _normalise(name)
    s = _ALIASES.get(s, s)
    if s in _FIXED:
        return _FIXED[s]()
    if m := _W.match(s):
        return wreath(int(m.group(1)))
    if m := _T.match(s):
        n = int(m.group(1))
        return torus(n, int(m.group(2)) if m.group(2) else n)
    if m := _CI.match(s):
        return circulant(int(m.group(1)), (int(m.group(2)), int(m.group(3))))
    raise KeyError(f"unknown graph name {name!r}; known fixed graphs: {graph_names()}, "
                   "families: W(n,2), T(n,m), Ci_n(a,b)")


def graph_names() -> list[str]:
    '''
    Canonical names of the fixed (parameter-free) graphs known to `named_graph`.

    Returns:
        list[str]: e.g. ``["K5", "octahedron", "K44", ...]``.
    '''
    return ["K5", "octahedron", "K44", "Folkman", "Doyle-Holt", "graph_14_2", "dipole"]


def standard_graphs() -> dict[str, nx.Graph]:
    r'''
    The reference collection of the correlation surveys (all $N \le 25$).

    Vertex-transitive representatives of every symmetric family plus the
    (14,2) and Folkman graphs: K5, octahedron, K44, T(3,3), T(4,4), T(5,5),
    W(6,2), W(8,2), W(12,2), Ci10(1,2), Ci16(1,2), graph_14_2, Folkman.
    Doyle--Holt ($N = 27$) is not included; see `doyle_holt`.

    Returns:
        dict[str, nx.Graph]: name -> graph, in the order above. Each name is
            accepted by `named_graph`.
    '''
    return {
        "K5": k5(),
        "octahedron": octahedron(),
        "K44": k44(),
        "T(3,3)": torus(3),
        "T(4,4)": torus(4),
        "T(5,5)": torus(5),
        "W(6,2)": wreath(6),
        "W(8,2)": wreath(8),
        "W(12,2)": wreath(12),
        "Ci10(1,2)": ring(10),
        "Ci16(1,2)": ring(16),
        "graph_14_2": graph_14_2(),
        "Folkman": folkman(),
    }
