"""
Compiling a spin network into a quantum circuit.

A closed 4-regular graph is compiled node by node along a topological order.
Each node becomes one gate block (`spinnet_mi.blocks`) chosen by its in-degree
d in that order: the block consumes the d wires of the links already built,
creates `NEW_QUBITS[d]` fresh ones, and leaves `PROJECTIONS[d]` wires to be
postselected on |0>. What survives postselection is the spin-network state on
the N intertwiner (k) qubits -- the same state `spinnet_mi.network.flat_network`
contracts, so the two can be cross-checked against each other.

Contents
--------
1. Cost model           tables measured from the A-E blocks
2. Orderings            beam search (min width), annealing (Pareto), colouring
3. Circuit generation   build_circuit / projected_state / circuit_state
4. Cost analysis        metrics / circuit_depth

The ordering and cost functions need only networkx and numpy. Circuit
generation and analysis additionally need PennyLane, imported lazily, so this
module can be imported without it: `pip install "spinnet-mi[circuits]"`.

Usage example:

```python
import networkx as nx
import spinnet_mi as sm

spec = sm.build_circuit(nx.complete_graph(5))
spec["n_wires"]                                    # 12
"".join(spec["types"][node] for node in spec["order"])   # 'ABCDE'
```
"""

import random

import networkx as nx
import numpy as np

__all__ = ["BLOCK_NAME", "NEW_QUBITS", "PROJECTIONS", "TWO_QUBIT_GATES",
           "ONE_QUBIT_GATES", "BLOCK_DEPTH", "LAYOUT",
           "indegrees", "metrics", "min_width_order", "min_depth_order",
           "pareto_order", "build_circuit", "projected_state",
           "circuit_state", "circuit_depth"]

# --------------------------------------------------------------------------
# 1. Cost model
# --------------------------------------------------------------------------
# All tables are keyed by the node's in-degree d in the topological order,
# which alone selects the block type. Gate counts and depths were measured
# from the block definitions in `spinnet_mi.blocks`.

BLOCK_NAME = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}
NEW_QUBITS = {0: 5, 1: 4, 2: 2, 3: 1, 4: 0}
PROJECTIONS = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}
TWO_QUBIT_GATES = {d: 9 for d in range(5)}      # identical for every block
ONE_QUBIT_GATES = {0: 8, 1: 9, 2: 14, 3: 15, 4: 16}
BLOCK_DEPTH = {0: 11, 1: 12, 2: 20, 3: 17, 4: 17}

# Wiring convention of each block, recovered numerically: every block's tensor
# was matched against block A's tensor with indices lowered by the metric g,
# over all permutations of the four legs (agreement 1.0 in every case).
#   in_wires / in_slots   block wires carrying incoming links -> their m index
#   out_wires / out_slots block wires carrying outgoing links -> their m index
#   k                     block wire carrying the node's internal index k
# NOTE blocks B and D are interleaved: they are NOT "outgoing legs first", so
# the slot pattern cannot be reproduced by reordering an edge list.
LAYOUT = {
    0: dict(name="A", in_wires=[],           in_slots=[],
            out_wires=[1, 2, 3, 4],          out_slots=[0, 1, 2, 3], k=0),
    1: dict(name="B", in_wires=[1],          in_slots=[1],
            out_wires=[2, 3, 4],             out_slots=[0, 3, 2],    k=0),
    2: dict(name="C", in_wires=[0, 1],       in_slots=[2, 3],
            out_wires=[2, 3],                out_slots=[0, 1],       k=0),
    3: dict(name="D", in_wires=[0, 1, 2],    in_slots=[3, 2, 1],
            out_wires=[3],                   out_slots=[0],          k=0),
    4: dict(name="E", in_wires=[0, 1, 2, 3], in_slots=[0, 1, 2, 3],
            out_wires=[],                    out_slots=[],           k=0),
}


def _reject_loops(G: nx.Graph) -> None:
    '''
    The circuit compiler handles parallel links but not self-loops: a block
    consumes links from earlier nodes and creates links to later ones, and a
    loop joins two legs of the same node. A node with a self-loop is in a fixed
    pure state and acts on the rest as a single link (two-link reduction), so
    remove it -- join its two neighbours by a link -- before compiling.
    '''
    loops = sorted({e[0] for e in nx.selfloop_edges(G)})
    if loops:
        raise ValueError(f"self-loops at nodes {loops}: not supported by the circuit "
                         "compiler; reduce them first (a node with a self-loop is a "
                         "pure qubit and acts on the rest as a single link)")


def indegrees(G: nx.Graph, order: list) -> dict:
    '''
    Number of links from earlier nodes into each node, i.e. its block type.
    Parallel links count with their multiplicity.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph without
            self-loops (parallel links allowed).
        order (list): topological order of the nodes (any permutation).
    Returns:
        dict: node -> in-degree in `order`, a key of BLOCK_NAME/LAYOUT.
    '''
    _reject_loops(G)
    pos = {v: i for i, v in enumerate(order)}
    return {v: sum(1 for _, u in G.edges(v) if pos[u] < pos[v]) for v in G}


def metrics(G: nx.Graph, order: list) -> dict:
    '''
    Cost summary for one ordering.

    For a 4-regular graph sum_v indeg(v) = |E| = 2n regardless of the order,
    so the qubit count collapses to

        qubits = sum_v (4 - indeg v) + #{v: indeg v <= 1}
               = 2n + #{v: indeg(v) <= 1}

    and only the number of type A and B nodes matters. Two further identities
    follow and remove two apparent objectives:

        projections     = qubits - n     (every qubit is a k qubit or projected)
        two-qubit gates = 9n             (every block has exactly 9)

    Postselection probability was measured to depend on the order only through
    the qubit count, as p = const(G) * 2**-qubits, so each surplus qubit halves
    p and doubles the required number of shots.

    `depth_model` is the critical path through the DAG weighted by block depth;
    it ranks orderings correctly but overestimates the compiled depth. Use
    circuit_depth() for the real figure.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            allowed, no self-loops.
        order (list): topological order of the nodes.
    Returns:
        dict: qubits, projections, depth_model, one_qubit_gates,
        two_qubit_gates, blocks (the block-name string) and relative_shots
        (cost in shots relative to the 2n+2 qubit floor).
    '''
    d = indegrees(G, order)
    pos = {v: i for i, v in enumerate(order)}
    n = G.number_of_nodes()

    qubits = 2 * n + sum(1 for v in G if d[v] <= 1)
    finish = {}
    for v in order:
        finish[v] = BLOCK_DEPTH[d[v]] + max(
            (finish[u] for u in G[v] if pos[u] < pos[v]), default=0)

    return dict(qubits=qubits,
                projections=qubits - n,
                depth_model=max(finish.values()),
                one_qubit_gates=sum(ONE_QUBIT_GATES[d[v]] for v in G),
                two_qubit_gates=9 * n,
                blocks="".join(BLOCK_NAME[d[v]] for v in order),
                relative_shots=2 ** (qubits - (2 * n + 2)))


# --------------------------------------------------------------------------
# 2. Orderings
# --------------------------------------------------------------------------

def min_width_order(G: nx.Graph, beam_width: int = 300, seed: int = 0) -> list:
    '''
    Beam search over topological orders minimising #{v: indeg(v) <= 1}, i.e.
    minimising the qubit count.

    On every instance small enough for an exhaustive subset DP (n <= 22) this
    matched the exact optimum. The absolute floor is 2n+2, not the 2n+1 quoted
    in the paper: the first node has indeg 0 and the second has only one
    predecessor available, so at least two nodes are always of type A or B.
    A multigraph with a double link between the first two nodes can reach 2n+1.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            allowed, no self-loops.
        beam_width (int): states kept per layer; larger is slower and no worse.
        seed (int): tie-break seed, for reproducibility.
    Returns:
        list: node order minimising the number of qubits.
    '''
    _reject_loops(G)
    rng = random.Random(seed)
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    if G.is_multigraph():
        # neighbours with their link multiplicity: the in-degree counts links
        multi = [[(idx[u], G.number_of_edges(v, u)) for u in G[v]] for v in nodes]

        def small_indegree(i, S):
            return sum(m for j, m in multi[i] if S >> j & 1) <= 1
    else:
        mask = [sum(1 << idx[u] for u in G[v]) for v in nodes]

        def small_indegree(i, S):
            return (mask[i] & S).bit_count() <= 1

    level = {0: (0, [])}
    for _ in range(n):
        nxt = {}
        for S, (cost, order) in level.items():
            for i in range(n):
                if S >> i & 1:
                    continue
                c = cost + (1 if small_indegree(i, S) else 0)
                T = S | 1 << i
                if T not in nxt or c < nxt[T][0]:
                    nxt[T] = (c, order + [i])
        level = dict(sorted(nxt.items(),
                            key=lambda kv: (kv[1][0], rng.random()))[:beam_width])

    _, (_, order) = min(level.items(), key=lambda kv: kv[1][0])
    return [nodes[t] for t in order]


def min_depth_order(G: nx.Graph, strategy: str = "DSATUR") -> list:
    '''
    Ordering by colour class, which is depth-optimal.

    By the Gallai-Roy theorem every acyclic orientation contains a directed
    path on at least chi(G) vertices, and orienting from lower to higher colour
    attains that bound. So the layered partition into independent sets is
    exactly the depth-optimal orientation - and a poor one for width.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            allowed, no self-loops.
        strategy (str): networkx greedy_color strategy.
    Returns:
        list: depth-optimal node order.
    '''
    _reject_loops(G)
    colour = nx.coloring.greedy_color(nx.Graph(G), strategy=strategy)
    return sorted(G.nodes(), key=lambda v: colour[v])


def pareto_order(G: nx.Graph, lam: float, iterations: int = 40000,
                 seed: int = 0) -> list:
    '''
    Annealing over orders minimising  qubits + lam * depth_model.

    lam = 0 recovers minimum width; large lam approaches minimum depth. The
    trade-off is steeply asymmetric because shots scale as 2**qubits.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            allowed, no self-loops.
        lam (float): weight of depth relative to qubits.
        iterations (int): annealing steps.
        seed (int): RNG seed.
    Returns:
        list: node order minimising the weighted objective.
    '''
    rng = random.Random(seed)
    order = list(G.nodes())
    rng.shuffle(order)

    def f(o):
        m = metrics(G, o)
        return m["qubits"] + lam * m["depth_model"]

    cur = f(order)
    best, best_order = cur, order[:]
    for it in range(iterations):
        T = 8.0 * (0.02 / 8.0) ** (it / iterations)
        i, j = rng.randrange(len(order)), rng.randrange(len(order))
        order[i], order[j] = order[j], order[i]
        c = f(order)
        if c <= cur or rng.random() < np.exp(-(c - cur) / T):
            cur = c
            if c < best:
                best, best_order = c, order[:]
        else:
            order[i], order[j] = order[j], order[i]
    return best_order


# --------------------------------------------------------------------------
# 3. Circuit generation
# --------------------------------------------------------------------------

def build_circuit(G: nx.Graph, order: list = None, holonomies: dict = None,
                  blocks=None) -> dict:
    '''
    Compile the graph into a PennyLane circuit.

    `pairs` is an OUTPUT, not an input. The slot pattern demanded by blocks B
    and D is interleaved and cannot be produced by any ordering of an edge
    list, so the slots are assigned here and reported; feeding them to
    `spinnet_mi.get_network` builds the tensor network of the same state.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links are allowed, self-loops are not (reduce
            them first, see _reject_loops).
        order (list): topological order; default `min_width_order(G)`.
        holonomies (dict): {(u, v): 2x2 array} for the link oriented u->v in
            the spin network; for parallel links of a multigraph use
            {(u, v, key): ...} with the MultiGraph edge key ((u, v) is accepted
            only if there is a single link between u and v). Where the topological order reverses a link, the
            inverse is used. Default None is the flat (trivial-holonomy) state.
            Convention (verified against the tensor network): h acts on the
            leg at the TARGET node v. With the link matrix L[i, j] carrying
            index i at u and j at v, the equivalent network uses
            L' = singlet @ h.T, i.e. L'[i, j] = sum_k h[j, k] singlet[i, k].
            Inserting a holonomy always changes the postselection probability,
            even on links where it leaves the normalised state invariant.
        blocks (module or dict): gate blocks keyed "A".."E"; default
            `spinnet_mi.blocks` (needs PennyLane).
    Returns:
        dict: with keys n_wires (total qubit count), res (wires carrying the k
        indices, one per node, in `order`), proj (wires to postselect on |0>),
        circuit (nullary function queueing the gates), pairs (leg pairs, leg =
        4*node + slot, same format as `edges_to_pairs`), k_wire, types, order,
        slot, plan and directed.
    '''
    if blocks is None:
        from . import blocks
    gate = (blocks if isinstance(blocks, dict) else
            {"A": blocks.circA, "B": blocks.circB, "C": blocks.circC,
             "D": blocks.circD, "E": blocks.circE})

    _reject_loops(G)
    if order is None:
        order = min_width_order(G)
    pos = {v: i for i, v in enumerate(order)}
    # A link is (u, v) for a simple graph and (u, v, key) for a multigraph, so
    # that parallel links are distinct dictionary keys (wires, slots).
    links = list(G.edges(keys=True)) if G.is_multigraph() else list(G.edges())
    directed = [(e[0], e[1]) + tuple(e[2:]) if pos[e[0]] < pos[e[1]]
                else (e[1], e[0]) + tuple(e[2:]) for e in links]

    def holonomy(e):
        '''Holonomy of the oriented link e (None = identity).'''
        if not holonomies:
            return None
        a, b, rest = e[0], e[1], tuple(e[2:])
        if (a, b) + rest in holonomies:
            return holonomies[(a, b) + rest]
        if (b, a) + rest in holonomies:                 # given for u <- v
            return np.conjugate(holonomies[(b, a) + rest]).T
        if rest and ((a, b) in holonomies or (b, a) in holonomies):
            if G.number_of_edges(a, b) > 1:
                raise ValueError(f"holonomy given for ({a}, {b}) but there are "
                                 f"{G.number_of_edges(a, b)} links between them; "
                                 "key parallel links as (u, v, key)")
            if (a, b) in holonomies:
                return holonomies[(a, b)]
            return np.conjugate(holonomies[(b, a)]).T
        return None

    incoming = {v: [] for v in G}
    outgoing = {v: [] for v in G}
    for e in directed:
        outgoing[e[0]].append(e)
        incoming[e[1]].append(e)
    for v in G:                                   # canonical link order
        incoming[v].sort(key=lambda e: pos[e[0]])
        outgoing[v].sort(key=lambda e: pos[e[1]])

    wire, slot = {}, {}
    next_free = 0
    plan, k_wire, proj, types = [], {}, [], {}

    for v in order:
        d = len(incoming[v])
        lay = LAYOUT[d]
        fresh = list(range(next_free, next_free + NEW_QUBITS[d]))
        next_free += NEW_QUBITS[d]

        wires = [None] * (d + NEW_QUBITS[d])
        it = iter(fresh)
        if d <= 1:                                # blocks A and B: k is fresh
            wires[lay["k"]] = next(it)
        for w, s, e in zip(lay["in_wires"], lay["in_slots"], incoming[v]):
            wires[w] = wire[e]
            slot[(e, v)] = s
        for w, s, e in zip(lay["out_wires"], lay["out_slots"], outgoing[v]):
            q = next(it)
            wires[w] = q
            wire[e] = q
            slot[(e, v)] = s

        k_wire[v] = wires[lay["k"]]
        types[v] = lay["name"]
        proj += [wires[w] for w in lay["in_wires"] if w != lay["k"]]
        plan.append((lay["name"], wires, v))

    def circuit():
        import pennylane as qml
        done = set()
        for name, wires, v in plan:
            for e in incoming[v]:                 # holonomy just before use
                if e in done:
                    continue
                done.add(e)
                h = holonomy(e)
                if h is not None:
                    qml.QubitUnitary(np.asarray(h), wires=wire[e])
            gate[name](wires=wires)

    pairs = [(4 * e[0] + slot[(e, e[0])], 4 * e[1] + slot[(e, e[1])])
             for e in directed]

    return dict(n_wires=next_free, res=[k_wire[v] for v in order], proj=proj,
                circuit=circuit, pairs=pairs, k_wire=k_wire, types=types,
                order=order, slot=slot, plan=plan, directed=directed)


def _device(n_wires):
    """lightning.qubit if the plugin is installed, else default.qubit."""
    import pennylane as qml
    try:
        return qml.device("lightning.qubit", wires=n_wires)
    except Exception:
        return qml.device("default.qubit", wires=n_wires)


def projected_state(spec: dict) -> tuple:
    '''
    Run the circuit and postselect: the normalised state on the k wires.

    Args:
        spec (dict): output of `build_circuit`.
    Returns:
        tuple: (state, p) where `state` is the normalised 2**N vector on the k
        wires, ordered as `spec["res"]` (i.e. by `spec["order"]`), and `p` the
        postselection probability.
    '''
    import pennylane as qml
    dev = _device(spec["n_wires"])

    @qml.qnode(dev)
    def run():
        spec["circuit"]()
        return qml.state()

    psi = np.asarray(run()).reshape([2] * spec["n_wires"])
    res, proj = spec["res"], spec["proj"]
    psi = np.transpose(psi, res + proj).reshape(2 ** len(res), 2 ** len(proj))
    v = psi[:, 0]
    p = float(np.vdot(v, v).real)
    return v / np.sqrt(p), p


def circuit_state(G: nx.Graph, order: list = None, holonomies: dict = None,
                  blocks=None) -> np.ndarray:
    '''
    The compiled spin-network state as a tensor indexed by NODE LABEL.

    `projected_state` returns the k qubits in compilation order; this
    transposes them back to node order 0..N-1, so the result is directly
    comparable with `contract_state(flat_network(G))` (up to a global phase,
    which no observable depends on).

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links allowed, no self-loops.
        order (list): topological order; default `min_width_order(G)`.
        holonomies (dict): see `build_circuit`.
        blocks (module or dict): see `build_circuit`.
    Returns:
        np.ndarray: normalised array of shape (2,)*N, axis i = node i.
    '''
    spec = build_circuit(G, order=order, holonomies=holonomies, blocks=blocks)
    v, _ = projected_state(spec)
    N = G.number_of_nodes()
    psi = v.reshape([2] * N)
    # axis j of psi is spec["order"][j]; move it to axis spec["order"][j]
    return np.transpose(psi, np.argsort(spec["order"]))


def circuit_depth(G: nx.Graph, order: list = None, blocks=None) -> int:
    '''
    Real depth after expanding into elementary gates (ASAP schedule).

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            allowed, no self-loops.
        order (list): topological order; default `min_width_order(G)`.
        blocks (module or dict): see `build_circuit`.
    Returns:
        int: circuit depth in elementary gates.
    '''
    import pennylane as qml
    with qml.tape.QuantumTape() as tape:
        build_circuit(G, order=order, blocks=blocks)["circuit"]()
    t = {}
    for op in tape.operations:
        k = 1 + max((t.get(w, 0) for w in op.wires), default=0)
        for w in op.wires:
            t[w] = k
    return max(t.values())
