r"""
Compiling a spin network into a quantum circuit.

A closed 4-regular graph is compiled node by node along a topological order.
Each node becomes one gate block (`spinnet.blocks`) chosen by its in-degree
$d$ in that order: the block consumes the $d$ wires of the links already built,
creates `NEW_QUBITS[d]` fresh ones, and leaves `PROJECTIONS[d]` wires to be
postselected on $|0\rangle$. What survives postselection is the spin-network state on
the $N$ intertwiner ($k$) qubits -- the state `spinnet.network.flat_network`
contracts, in the intertwiner basis fixed by the compiler's leg slots, or in
the one of any requested slots (`build_circuit(..., pairs=...)`), so the two
can be cross-checked against each other.

A self-loop is prepared as a singlet on two fresh wires and enters its node's
block as two incoming legs, so graphs with parallel links and self-loops
compile like simple ones.

Contents:

1. Cost model -- tables measured from the A-E blocks.
2. Orderings -- beam search (min width), annealing (Pareto), colouring.
3. Circuit generation -- `build_circuit`, `projected_state`, `circuit_state`.
4. Cost analysis -- `metrics`, `circuit_depth`.

The ordering and cost functions need only networkx and numpy. Circuit
generation and analysis additionally need PennyLane, imported lazily, so this
module can be imported without it: `pip install "spinnet[circuits]"`.

Usage example:

```python
import networkx as nx
import spinnet as sn

spec = sn.build_circuit(nx.complete_graph(5))
spec["n_wires"]                                    # 12
"".join(spec["types"][node] for node in spec["order"])   # 'ABCDE'
```
"""

import random

import networkx as nx
import numpy as np

from .network import _resolve_holonomies, check_four_valent

__all__ = ["BLOCK_NAME", "NEW_QUBITS", "PROJECTIONS", "TWO_QUBIT_GATES",
           "ONE_QUBIT_GATES", "BLOCK_DEPTH", "LAYOUT", "LOOP_ONE_QUBIT_GATES",
           "LOOP_TWO_QUBIT_GATES", "LOOP_DEPTH",
           "indegrees", "metrics", "min_width_order", "min_depth_order",
           "pareto_order", "build_circuit", "projected_state",
           "circuit_state", "circuit_depth"]

# --------------------------------------------------------------------------
# 1. Cost model
# --------------------------------------------------------------------------
# All tables are keyed by the node's in-degree d in the topological order,
# which alone selects the block type. Gate counts and depths were measured
# from the block definitions in `spinnet.blocks`.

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
# Each block takes incoming links in fixed slots, so the slots follow from the
# topological order and in general match no ordering of an edge list (even
# with blocks A, C, E only, e.g. ring(10)); build_circuit(pairs=...) moves them
# to any requested slots with one one-qubit gate per node.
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


# A self-loop is prepared as a singlet on two fresh wires (X on both, H, CNOT)
# and enters its node as two incoming legs, so each loop adds 2 wires, 2 to
# the node's in-degree, 3 one-qubit gates, 1 two-qubit gate and depth 3.
LOOP_ONE_QUBIT_GATES = 3
LOOP_TWO_QUBIT_GATES = 1
LOOP_DEPTH = 3


def _loop_counts(G: nx.Graph) -> dict:
    '''Number of self-loops at each node.'''
    return {v: G.number_of_edges(v, v) for v in G}


def _slot_gate(sigma: list) -> np.ndarray:
    r'''
    Gate on a node's k qubit that moves its legs to other slots.

    Permuting the legs of the intertwiner maps the two-dimensional intertwiner
    space to itself, so it acts on the k qubit as a real orthogonal $2\times2$
    matrix, one of six (the 2-dim irrep of $S_3 = S_4/V_4$): moving the legs
    changes the intertwiner basis of the node, not the state.

    Args:
        sigma (list of int): `sigma[c]` is the new slot of the leg now in slot
            `c`; a permutation of 0..3.

    Returns:
        np.ndarray: real orthogonal $2\times2$ matrix to apply to the node's k
            qubit, after which the state is that of the network with each leg
            in slot `sigma[c]` (checked against `get_network` in the tests).
    '''
    from .tensors import get_iota
    iota = get_iota()
    moved = iota.transpose([0] + [1 + s for s in sigma]).reshape(2, 16)
    return moved @ iota.reshape(2, 16).T


def _requested_slots(links: list, directed: list, pairs, N: int) -> dict:
    r'''
    Validate a requested leg pairing and key it like `build_circuit`'s slots.

    Args:
        links (list): the links of G in `G.edges()` order (`(u, v)` or
            `(u, v, key)`).
        directed (list): the same links oriented along the compilation order.
        pairs (list of tuple of int): one `(leg, leg)` per link, aligned with
            `links`, `leg = 4*node + slot`. For a link between distinct nodes
            the two legs may come in either order; for a self-loop the first
            leg is the source end and the second the target end.
        N (int): number of nodes.

    Returns:
        dict: `{(directed link, node): slot}`; for a self-loop the value is
            `(source slot, target slot)`.

    Raises:
        ValueError: if `pairs` has the wrong length, does not use every leg
            `0..4N-1` exactly once, or puts a leg at a node the link does not
            touch.
    '''
    pairs = [tuple(int(x) for x in p) for p in pairs]
    if len(pairs) != len(links) or any(len(p) != 2 for p in pairs):
        raise ValueError(f"pairs must hold one (leg, leg) pair per link, "
                         f"{len(links)} in all, aligned with G.edges()")
    if sorted(x for p in pairs for x in p) != list(range(4 * N)):
        raise ValueError(f"pairs must use every leg 0..{4 * N - 1} exactly once")
    target = {}
    for e, d, (a, b) in zip(links, directed, pairs):
        u, v = e[0], e[1]
        if u == v:
            if a // 4 != u or b // 4 != u:
                raise ValueError(f"pairs entry {(a, b)} does not match the "
                                 f"self-loop {e}")
            target[(d, u)] = (a % 4, b % 4)
            continue
        if (a // 4, b // 4) == (v, u):
            a, b = b, a
        if (a // 4, b // 4) != (u, v):
            raise ValueError(f"pairs entry {(a, b)} does not match the link {e}")
        target[(d, u)] = a % 4
        target[(d, v)] = b % 4
    return target


def indegrees(G: nx.Graph, order: list) -> dict:
    '''
    Number of incoming legs of each node's block, i.e. its block type.

    These are the links from earlier nodes, counted with their multiplicity,
    plus 2 for every self-loop: a loop is prepared as a singlet on two fresh
    wires and enters its node as two incoming legs.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            and self-loops allowed.
        order (list): topological order of the nodes (any permutation).

    Returns:
        dict: node -> in-degree in `order`, a key of `BLOCK_NAME`/`LAYOUT`.

    Caveats:
        - `order` must contain every node of G; a missing node raises KeyError.
        - 4-valence is not checked: for other degrees the in-degree may not be
          a key of `BLOCK_NAME`/`LAYOUT`.
    '''
    pos = {v: i for i, v in enumerate(order)}
    loops = _loop_counts(G)
    return {v: sum(1 for _, u in G.edges(v) if pos[u] < pos[v]) + 2 * loops[v]
            for v in G}


def metrics(G: nx.Graph, order: list) -> dict:
    r'''
    Cost summary for one ordering.

    For a 4-regular graph $\sum_v \mathrm{indeg}(v) = |E| + \ell = 2n + \ell$
    regardless of the order, where $\ell$ is the number of self-loops (each
    loop is two incoming legs of its node, prepared on two fresh wires). The
    qubit count therefore collapses to

    $$
    \begin{aligned}
    \text{qubits} &= \sum_v \bigl(4 - \mathrm{indeg}(v)\bigr) + 2\ell + \#\{v : \mathrm{indeg}(v) \le 1\} \\
    &= 2n + \ell + \#\{v : \mathrm{indeg}(v) \le 1\}
    \end{aligned}
    $$

    and only the number of type A and B nodes matters. Two further identities
    follow and remove two apparent objectives:

    $$
    \begin{aligned}
    \text{projections} &= \text{qubits} - n && \text{(every qubit is a k qubit or projected)} \\
    \text{two-qubit gates} &= 9n + \ell && \text{(every block has exactly 9, every loop 1)}
    \end{aligned}
    $$

    Postselection probability was measured to depend on the order only through
    the qubit count, as $p = \mathrm{const}(G)\cdot 2^{-\text{qubits}}$, so each
    surplus qubit halves $p$ and doubles the required number of shots.

    `depth_model` is the critical path through the DAG weighted by block depth
    (plus `LOOP_DEPTH` for a node with a self-loop); it ranks orderings
    correctly but overestimates the compiled depth. Use `circuit_depth()` for
    the real figure.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            and self-loops allowed.
        order (list): topological order of the nodes (a permutation of all
            nodes).

    Returns:
        dict: qubits (int, total wires; equals `n_wires` of `build_circuit`),
            projections (int, wires postselected on $|0\rangle$), depth_model (int,
            block-depth-weighted critical path), one_qubit_gates and
            two_qubit_gates (int totals), blocks (str, block letters A-E in
            `order`) and relative_shots (cost in shots relative to the $2n+2$
            qubit floor, $2^{\text{qubits} - 2n - 2}$; 0.5 for a multigraph
            reaching $2n+1$).

    Caveats:
        - The qubit and projection formulas assume a 4-regular graph, which is
          not validated; an in-degree above 4 raises KeyError.
        - The tables are measured from the default `spinnet.blocks`; custom
          blocks passed to `build_circuit` are not reflected.
        - depth_model overestimates the compiled depth (use `circuit_depth`);
          the $2^{-\text{qubits}}$ scaling of the postselection probability is
          empirical.
    '''
    d = indegrees(G, order)
    pos = {v: i for i, v in enumerate(order)}
    n = G.number_of_nodes()
    loops = _loop_counts(G)
    n_loops = sum(loops.values())

    qubits = 2 * n + n_loops + sum(1 for v in G if d[v] <= 1)
    finish = {}
    for v in order:
        finish[v] = BLOCK_DEPTH[d[v]] + max(
            [finish[u] for u in G[v] if pos[u] < pos[v]]
            + [LOOP_DEPTH if loops[v] else 0])

    return dict(qubits=qubits,
                projections=qubits - n,
                depth_model=max(finish.values()),
                one_qubit_gates=sum(ONE_QUBIT_GATES[d[v]] for v in G)
                + LOOP_ONE_QUBIT_GATES * n_loops,
                two_qubit_gates=9 * n + LOOP_TWO_QUBIT_GATES * n_loops,
                blocks="".join(BLOCK_NAME[d[v]] for v in order),
                relative_shots=2 ** (qubits - (2 * n + 2)))


# --------------------------------------------------------------------------
# 2. Orderings
# --------------------------------------------------------------------------

def min_width_order(G: nx.Graph, beam_width: int = 300, seed: int = 0) -> list:
    r'''
    Beam search over topological orders minimising
    $\#\{v : \mathrm{indeg}(v) \le 1\}$, i.e. minimising the qubit count.

    On every instance small enough for an exhaustive subset DP ($n \le 22$) this
    matched the exact optimum. The absolute floor is $2n+2$, not the $2n+1$ quoted
    in the paper: the first node has indeg 0 and the second has only one
    predecessor available, so at least two nodes are always of type A or B.
    A multigraph with a double link between the first two nodes can reach $2n+1$.
    A self-loop costs one extra qubit, but its node is never of type A or B
    (see `metrics`).

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            and self-loops allowed.
        beam_width (int): states (visited node subsets) kept per layer;
            default 300; larger is slower and no worse.
        seed (int): tie-break seed, for reproducibility; default 0.

    Returns:
        list: node labels in the order found, minimising the number of qubits.

    Caveats:
        - Beam search is a heuristic: optimality was observed for $n \le 22$ but
          is not guaranteed for larger graphs.
        - Equal-cost states are ranked randomly, so different seeds may return
          different (equally good) orders.
    '''
    rng = random.Random(seed)
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    loops = _loop_counts(G)
    # A self-loop adds 2 to its node's in-degree (see `indegrees`), so a node
    # with a loop is never of type A or B. Its own bit is never in S.
    has_loop = [loops[v] > 0 for v in nodes]
    if G.is_multigraph():
        # neighbours with their link multiplicity: the in-degree counts links
        multi = [[(idx[u], G.number_of_edges(v, u)) for u in G[v] if u != v]
                 for v in nodes]

        def small_indegree(i, S):
            return (not has_loop[i]
                    and sum(m for j, m in multi[i] if S >> j & 1) <= 1)
    else:
        mask = [sum(1 << idx[u] for u in G[v] if u != v) for v in nodes]

        def small_indegree(i, S):
            return not has_loop[i] and (mask[i] & S).bit_count() <= 1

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
    r'''
    Ordering by colour class, which is depth-optimal for an optimal colouring.

    By the Gallai-Roy theorem every acyclic orientation contains a directed
    path on at least $\chi(G)$ vertices, and orienting from lower to higher colour
    attains that bound. So the layered partition into independent sets is
    exactly the depth-optimal orientation - and a poor one for width.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            and self-loops allowed (loops are ignored by the colouring).
        strategy (str): networkx `greedy_color` strategy; default "DSATUR".

    Returns:
        list: node labels sorted by colour (ties in `G.nodes()` order).

    Caveats:
        - The colouring is greedy: if it uses more than $\chi(G)$ colours, the
          longest block path has up to that many nodes and is not optimal.
        - "Depth" here is the number of block layers, not `depth_model` or
          `circuit_depth`, and the order typically needs many qubits.
    '''
    simple = nx.Graph(G)                          # a loop does not constrain
    simple.remove_edges_from(list(nx.selfloop_edges(simple)))   # the colouring
    colour = nx.coloring.greedy_color(simple, strategy=strategy)
    return sorted(G.nodes(), key=lambda v: colour[v])


def pareto_order(G: nx.Graph, lam: float, iterations: int = 40000,
                 seed: int = 0) -> list:
    r'''
    Annealing over orders minimising `qubits + lam * depth_model`.

    `lam = 0` recovers minimum width; large `lam` approaches minimum depth. The
    trade-off is steeply asymmetric because shots scale as $2^{\text{qubits}}$.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            and self-loops allowed.
        lam (float): weight of `depth_model` relative to qubits.
        iterations (int): annealing steps (random swaps of two nodes); default
            40000.
        seed (int): RNG seed for the initial shuffle and the moves; default 0.

    Returns:
        list: best node order found for the weighted objective.

    Caveats:
        - Simulated annealing gives no optimality guarantee; `lam = 0` does not
          reproduce `min_width_order` exactly. Prefer that for pure width.
        - Every step recomputes `metrics` ($O(n)$ work), so the default 40000
          steps can be slow on large graphs.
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
                  blocks=None, pairs: list = None) -> dict:
    r'''
    Compile the graph into a PennyLane circuit.

    Each block takes its incoming links in fixed slots and puts its outgoing
    links in the others (`LAYOUT`), so by default the slots follow from the
    topological order and in general match no ordering of an edge list. They
    are reported as `pairs`; feeding them to `spinnet.get_network` builds the
    tensor network of the same state. Pass `pairs` to prepare the state with
    any other slot assignment, for example `edges_to_pairs(G.edges())`, the
    one of `flat_network(G)` and `holonomy_network(G, ...)`: moving legs
    between slots only changes the intertwiner basis of a node, so one fixed
    one-qubit gate on each node's k wire, appended after all blocks, does it
    (`slot_gates`). The wire count and the postselection probability are
    unchanged.

    A self-loop at node $v$ is prepared as the singlet
    $(|01\rangle - |10\rangle)/\sqrt2$ on two fresh wires (Pauli-$X$ on both,
    Hadamard, CNOT) and enters $v$'s block as two incoming legs, after the
    links from earlier nodes. Both wires are then postselected like any
    incoming link (or one becomes the k qubit), so a loop costs two wires and
    adds 2 to the in-degree of $v$.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops are allowed.
        order (list): topological order (a permutation of all nodes); default
            None uses `min_width_order(G)`.
        holonomies (dict): `{(u, v): h}` with $h$ a $2\times 2$ array, for the
            link oriented $u \to v$ in the spin network; for parallel links of
            a multigraph use `{(u, v, key): ...}` with the MultiGraph edge key
            (`(u, v)` is accepted only if there is a single link between $u$
            and $v$). Where the topological order reverses a link, the
            inverse is used. Default None is the flat (trivial-holonomy) state.
            Convention (verified against the tensor network): $h$ acts on the
            leg at the TARGET node $v$. With the link matrix $L_{ij}$ carrying
            index $i$ at $u$ and $j$ at $v$, the equivalent network uses
            `L' = singlet @ h.T`, i.e.
            $L'_{ij} = \sum_k h_{jk}\, \mathrm{singlet}_{ik}$.
            Inserting a holonomy in general changes the postselection
            probability, even on links where it leaves the normalised state
            invariant (a single holonomy rescales the unnormalised state by
            $\tfrac12\mathrm{tr}\,h$). The convention is shared with
            `spinnet.holonomy_network`; keys that match no link, and values
            that are not $2\times 2$ unitaries, raise ValueError. On a
            self-loop $(v, v)$ or $(v, v, key)$, $h$ acts on the wire of the
            loop's target end (the second leg in `pairs`), right after the
            singlet is prepared.
        blocks (module or dict): gate blocks, either a dict keyed "A".."E" or
            a module with functions `circA`..`circE`, each called as
            `f(wires=[...])`; default None uses `spinnet.blocks` (needs
            PennyLane).
        pairs (list of tuple of int): leg slots of the state to prepare, one
            `(leg, leg)` pair per link aligned with `G.edges()` (with keys for
            a MultiGraph), `leg = 4*node + slot`, as `edges_to_pairs` returns
            them. The two legs of a link between distinct nodes may come in
            either order; for a self-loop the second leg is the target end,
            where its holonomy acts. Default None keeps the compiler's own
            slots and adds no gates.

    Returns:
        dict: with keys n_wires (total qubit count), res (wires carrying the k
            indices, one per node, in `order`), proj (wires to postselect on
            $|0\rangle$),
            circuit (nullary function queueing the gates, including the holonomy
            `QubitUnitary`s; call it inside a QNode or tape), pairs (leg pairs,
            `leg = 4*node + slot`, same format as `edges_to_pairs`, aligned
            with `directed`), k_wire (node -> wire of its k qubit), types
            (node -> block letter), order (the order used), slot
            (`{(link, node): slot}`; for a self-loop the value is the pair
            `(source slot, target slot)`), plan (list of `(block letter,
            wires, node)` in `order`), directed (links oriented along
            `order`, `(u, v)` or `(u, v, key)`; a self-loop keeps its
            orientation), loop_wires (`{loop: (source wire, target
            wire)}`, the two wires its singlet is prepared on; empty without
            self-loops) and slot_gates (`{node: 2x2 real orthogonal matrix}`,
            the one-qubit gates appended on the k wires for the requested
            `pairs`; nodes whose gate is the identity are left out, and the
            dict is empty when `pairs` is None).

    Raises:
        ValueError: if G is not 4-valent with nodes labelled 0..N-1
            (`network.check_four_valent`; open spin networks are not
            supported), for a holonomy key that matches no link, a bare `(u, v)` key on parallel links, or a value that is
            not a $2\times 2$ unitary (see `network._resolve_holonomies`);
            if `pairs` has the wrong length, does not use every leg
            `0..4N-1` once, or puts a leg at a node its link does not touch.
        ImportError: if `blocks` is None and PennyLane is not installed.

    Caveats:
        - Without `pairs`, the state equals `flat_network(G)` only up to local
          unitaries (a change of intertwiner basis on each node): every MI
          agrees, state vectors do not.
        - The prepared state equals `get_network(links, spec["pairs"], iota)`
          exactly, with `links` ordered and oriented as `spec["directed"]`
          (`singlet @ h.T` where a holonomy acts). With
          `pairs=edges_to_pairs(G.edges())` it equals `flat_network(G)` or
          `holonomy_network(G, holonomies)` up to the global sign $(-1)^r$,
          $r$ the number of links that `order` orients against `G.edges()`
          (reversing a link flips the sign of its link matrix).
        - `metrics` does not count the slot gates: at most one one-qubit gate
          per node, at the end of its k wire (`circuit_depth` includes them
          when given the same `pairs`).
        - The `proj` wires must be postselected on $|0\rangle$; the full register is
          not the spin-network state.
    '''
    check_four_valent(G)
    if blocks is None:
        from . import blocks
    gate = (blocks if isinstance(blocks, dict) else
            {"A": blocks.circA, "B": blocks.circB, "C": blocks.circC,
             "D": blocks.circD, "E": blocks.circE})

    if order is None:
        order = min_width_order(G)
    pos = {v: i for i, v in enumerate(order)}
    # A link is (u, v) for a simple graph and (u, v, key) for a multigraph, so
    # that parallel links are distinct dictionary keys (wires, slots).
    links = list(G.edges(keys=True)) if G.is_multigraph() else list(G.edges())
    directed = [(e[0], e[1]) + tuple(e[2:]) if pos[e[0]] < pos[e[1]]
                else (e[1], e[0]) + tuple(e[2:]) for e in links]

    # Same key convention and validation as network.holonomy_network.
    hol_of = dict(zip(directed, _resolve_holonomies(G, holonomies, directed)))

    def holonomy(e):
        '''Holonomy of the oriented link e (None = identity).'''
        return hol_of[e]

    incoming = {v: [] for v in G}
    outgoing = {v: [] for v in G}
    loops = {v: [] for v in G}
    for e in directed:
        if e[0] == e[1]:
            loops[e[0]].append(e)
            continue
        outgoing[e[0]].append(e)
        incoming[e[1]].append(e)
    for v in G:                                   # canonical link order
        incoming[v].sort(key=lambda e: pos[e[0]])
        outgoing[v].sort(key=lambda e: pos[e[1]])

    # A self-loop enters its node as two incoming legs: a singlet prepared on
    # two fresh wires, its source end and then its target end. Loop ends are
    # (link, 0) and (link, 1); they come after the links from earlier nodes.
    ends = {v: incoming[v] + [(e, t) for e in loops[v] for t in (0, 1)]
            for v in G}

    wire, slot = {}, {}
    next_free = 0
    plan, k_wire, proj, types = [], {}, [], {}
    loop_wires = {}

    for v in order:
        d = len(ends[v])
        lay = LAYOUT[d]
        for e in loops[v]:
            loop_wires[e] = (next_free, next_free + 1)
            wire[(e, 0)], wire[(e, 1)] = loop_wires[e]
            next_free += 2
        fresh = list(range(next_free, next_free + NEW_QUBITS[d]))
        next_free += NEW_QUBITS[d]

        wires = [None] * (d + NEW_QUBITS[d])
        it = iter(fresh)
        if d <= 1:                                # blocks A and B: k is fresh
            wires[lay["k"]] = next(it)
        for w, s, e in zip(lay["in_wires"], lay["in_slots"], ends[v]):
            wires[w] = wire[e]
            slot[(e, v)] = s
        for w, s, e in zip(lay["out_wires"], lay["out_slots"], outgoing[v]):
            q = next(it)
            wires[w] = q
            wire[e] = q
            slot[(e, v)] = s
        for e in loops[v]:                        # (source slot, target slot)
            slot[(e, v)] = (slot.pop(((e, 0), v)), slot.pop(((e, 1), v)))

        k_wire[v] = wires[lay["k"]]
        types[v] = lay["name"]
        proj += [wires[w] for w in lay["in_wires"] if w != lay["k"]]
        plan.append((lay["name"], wires, v))

    def circuit():
        import pennylane as qml
        done = set()
        for name, wires, v in plan:
            for e in loops[v]:                    # singlet (|01> - |10>)/sqrt2
                a, b = loop_wires[e]
                qml.PauliX(wires=a)
                qml.PauliX(wires=b)
                qml.Hadamard(wires=a)
                qml.CNOT(wires=[a, b])
                h = holonomy(e)
                if h is not None:                 # acts on the target end
                    qml.QubitUnitary(np.asarray(h), wires=b)
            for e in incoming[v]:                 # holonomy just before use
                if e in done:
                    continue
                done.add(e)
                h = holonomy(e)
                if h is not None:
                    qml.QubitUnitary(np.asarray(h), wires=wire[e])
            gate[name](wires=wires)

    def legs(e):
        if e[0] == e[1]:
            s_src, s_tgt = slot[(e, e[0])]
            return 4 * e[0] + s_src, 4 * e[0] + s_tgt
        return 4 * e[0] + slot[(e, e[0])], 4 * e[1] + slot[(e, e[1])]

    # Requested slots: one fixed one-qubit gate per node on its k wire, after
    # all blocks, re-expresses the state in the requested intertwiner basis.
    slot_gates = {}
    if pairs is not None:
        target = _requested_slots(links, directed, pairs, G.number_of_nodes())
        sigma = {v: [None] * 4 for v in G}
        for (e, v), c in slot.items():
            t = target[(e, v)]
            for cs, ts in (zip(c, t) if e[0] == e[1] else [(c, t)]):
                sigma[v][cs] = ts
        for v in order:
            g = _slot_gate(sigma[v])
            if not np.allclose(g, np.eye(2), atol=1e-12):
                slot_gates[v] = g
        slot = target

    def circuit_with_slot_gates():
        import pennylane as qml
        circuit()
        for v, g in slot_gates.items():
            qml.QubitUnitary(g, wires=k_wire[v])

    pairs = [legs(e) for e in directed]

    return dict(n_wires=next_free, res=[k_wire[v] for v in order], proj=proj,
                circuit=circuit_with_slot_gates if slot_gates else circuit,
                pairs=pairs, k_wire=k_wire, types=types,
                order=order, slot=slot, plan=plan, directed=directed,
                loop_wires=loop_wires, slot_gates=slot_gates)


def _device(n_wires):
    """
    lightning.qubit if the plugin is installed, else default.qubit.

    Args:
        n_wires (int): number of wires of the device.

    Returns:
        pennylane.devices.Device: a state-vector simulator with `n_wires`
            wires.

    Raises:
        ImportError: if PennyLane is not installed.

    Caveats:
        - Any exception from lightning.qubit (not only a missing plugin) falls
          back silently to the slower default.qubit.
    """
    import pennylane as qml
    try:
        return qml.device("lightning.qubit", wires=n_wires)
    except Exception:
        return qml.device("default.qubit", wires=n_wires)


def projected_state(spec: dict) -> tuple:
    r'''
    Run the circuit and postselect: the normalised state on the k wires.

    Args:
        spec (dict): output of `build_circuit`; uses its circuit, n_wires,
            res and proj.

    Returns:
        tuple: (state, p) where `state` is the normalised $2^N$ vector on the k
            wires, ordered as `spec["res"]` (i.e. by `spec["order"]`), and `p` the
            postselection probability (exact, from the simulated state vector).

    Raises:
        ImportError: if PennyLane is not installed.

    Caveats:
        - The qubits are in compilation order, not node order; use
          `circuit_state` for an array indexed by node label.
        - The whole register (`n_wires`, at least $2N+1$ qubits) is simulated as
          a dense state vector, so memory grows as `2**n_wires`.
        - There is no vanishing-state check: if holonomies make $p = 0$ the
          returned state is NaN.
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
                  blocks=None, pairs: list = None) -> np.ndarray:
    '''
    The compiled spin-network state as a tensor indexed by NODE LABEL.

    `projected_state` returns the k qubits in compilation order; this
    transposes them back to node order 0..N-1, so the result equals the
    contracted network built from the reported leg pairing,
    `get_network(links, spec["pairs"], iota)`. With
    `pairs=edges_to_pairs(G.edges())` it equals
    `contract_state(flat_network(G))` (or `holonomy_network`) up to a global
    sign; without `pairs`, only up to local unitaries.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops allowed.
        order (list): topological order; default None uses
            `min_width_order(G)`.
        holonomies (dict): see `build_circuit`; default None (flat state).
        blocks (module or dict): see `build_circuit`; default None
            (`spinnet.blocks`).
        pairs (list of tuple of int): leg slots of the state, see
            `build_circuit`; default None keeps the compiler's slots.

    Returns:
        np.ndarray: normalised array of shape `(2,)*N`, axis $i$ = node $i$.

    Raises:
        ValueError: if a holonomy is invalid (see `build_circuit`).
        ImportError: if PennyLane is not installed.

    Caveats:
        - Without `pairs` the slot assignment differs from `flat_network(G)`:
          MI agrees, but the vectors differ by local unitaries.
        - The postselection probability is discarded; call `build_circuit`
          and `projected_state` to get it.
        - Simulates all `n_wires` qubits as a dense state vector (see
          `projected_state`).
    '''
    spec = build_circuit(G, order=order, holonomies=holonomies, blocks=blocks,
                         pairs=pairs)
    v, _ = projected_state(spec)
    N = G.number_of_nodes()
    psi = v.reshape([2] * N)
    # axis j of psi is spec["order"][j]; move it to axis spec["order"][j]
    return np.transpose(psi, np.argsort(spec["order"]))


def circuit_depth(G: nx.Graph, order: list = None, blocks=None,
                  pairs: list = None) -> int:
    '''
    Real depth after expanding into elementary gates (ASAP schedule).

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph; parallel links
            and self-loops allowed.
        order (list): topological order; default None uses
            `min_width_order(G)`.
        blocks (module or dict): see `build_circuit`; default None
            (`spinnet.blocks`).
        pairs (list of tuple of int): leg slots, see `build_circuit`; the
            slot gates they add are counted. Default None.

    Returns:
        int: circuit depth in elementary gates.

    Raises:
        ImportError: if PennyLane is not installed.

    Caveats:
        - Counts the gates as the blocks queue them (CRY, T, CNOT, ...), not
          a decomposition into a hardware-native gate set.
        - Built without holonomies, so holonomy `QubitUnitary` gates are not
          included.
    '''
    import pennylane as qml
    with qml.tape.QuantumTape() as tape:
        build_circuit(G, order=order, blocks=blocks, pairs=pairs)["circuit"]()
    t = {}
    for op in tape.operations:
        k = 1 + max((t.get(w, 0) for w in op.wires), default=0)
        for w in op.wires:
            t[w] = k
    return max(t.values())
