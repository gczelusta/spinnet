# Quick start

## Edge MI of a flat spin-network state

The highest-level entry points take a `networkx` graph (closed, 4-valent, nodes
labelled `0..N-1`; an `nx.MultiGraph` with parallel links and self-loops is
accepted too) and return `{(u, v): MI}` in **bits**, one entry per pair of
distinct adjacent nodes:

```python
import networkx as nx
import spinnet as sn

G = nx.complete_graph(5)                    # K5 is 4-regular

mi = sn.mi_from_graph(G)                    # MI on the edges of G
# {(0, 1): 0.12261..., (0, 2): 0.12261..., ...}

mi_full = sn.mi_from_graph(G, full=True)    # MI on ALL node pairs
```

For symmetric graphs, the orbit-reduced variant returns identical values with
$O(\#\text{orbits})$ contractions instead of one per node and edge:

```python
mi_sym = sn.mi_from_graph_symmetric(G)      # same numbers, far fewer RDMs
```

## Named graphs

The graphs that recur in the analysis are built in (`spinnet.graphs`), each with
a fixed labelling and edge order, so results are reproducible:

```python
sn.k5()                     # K5, the boundary of the 4-simplex (N = 5)
sn.octahedron()             # N = 6
sn.k44()                    # K_{4,4} (N = 8): zero MI on every edge
sn.folkman()                # Folkman (N = 20): edge- but not vertex-transitive
sn.doyle_holt()             # Doyle-Holt (N = 27): vertex- and edge- but not arc-transitive
sn.graph_14_2()             # the (14,2) graph: vanishing edge MI, not edge-transitive
sn.dipole()                 # two nodes, four parallel links (nx.MultiGraph)

sn.wreath(6)                # W(6,2) = Ci12(1,5)
sn.torus(5)                 # T(5,5) = C5 x C5; torus(n, m) for T(n,m)
sn.circulant(10, (1, 2))    # Ci10(1,2); ring(n) = Ci_n(1,2)

sn.named_graph("K_{4,4}")   # by name; also "Doyle-Holt", "W(8,2)", "T_{4,4}", "Ci_{16}(1,2)"
sn.standard_graphs()        # {"K5": ..., ..., "Folkman": ...}: the survey collection, N <= 25
```

Doyle-Holt is large for the default greedy contraction path: pass a cotengra
optimizer through `optimize=` (see `examples/example_cotengra.py`).

## Entanglement: concurrence of node pairs

MI measures total correlation. Whether two nodes are *entangled* is decided by
the concurrence of their two-qubit state (Wootters): $C=0$ if and only if the
state is separable, $C=1$ for a Bell pair. The concurrence functions mirror the
MI functions -- same options, same pairs and keys, symmetry reduction and
stored RDMs:

```python
c = sn.concurrence_from_graph(G)                     # adjacent pairs; K5: all 0
c_full = sn.concurrence_from_graph(G, full=True)     # all node pairs
c_sym = sn.concurrence_from_graph_symmetric(G)       # one RDM per pair orbit
sn.concurrence(net, 0, 1)                            # one pair, from a network
sn.concurrence_from_rdms(rdms, G=G)                  # from stored RDMs
sn.concurrence_from_rho(rho_ab)                      # any 4x4 density matrix
```

`sn.pair_structure(net, G, quantity)` evaluates any other function of the
two-node density matrix over the same pairs (with `symmetric=True` the function
must be invariant under local unitaries).

Pairs of single nodes are rarely entangled: a pair RDM is usually close to
maximally mixed (purity at most 1/3 already implies separability), and
entanglement is monogamous. Entanglement between **groups** of nodes is
measured by the logarithmic negativity
$E_N(A{:}B)=\log_2\lVert\rho_{AB}^{T_A}\rVert_1$ of the reduced state of
$A\cup B$ (in bits; $E_N>0$ certifies entanglement, $E_N=0$ is conclusive
only for two qubits or a qubit and a qutrit):

```python
sn.log_negativity(net, [0], [1, 2])         # node 0 vs. two neighbours; K5: 0.391
psi = sn.contract_state(net)                # many groups of one small state:
sn.log_negativity_from_state(psi, [0], [1, 2])
sn.log_negativity_from_rho(rho, positions)  # any density matrix of qubits
```

For a pure state of $A\cup B$ (e.g. $B$ = rest of the graph) $E_N$ equals the
Renyi-1/2 entropy of $A$.

### Concurrence of larger subsystems

The two-qubit (Wootters) concurrence has no closed form for mixed states of
larger subsystems. Two things are computable:

```python
sn.i_concurrence(net, [0, 1])               # node set vs the rest: exact (pure state),
                                            # sqrt(2(1 - Tr rho_A^2))
sn.concurrence_lower_bound_from_rho(rho_AB, positions_of_A, return_parts=True)
# {"bound", "ppt_norm", "realignment_norm"}: Chen-Albeverio-Fei lower bound from the
# partial transpose and the realignment of rho_AB (any dims: dims=(dA, dB))
```

A positive bound proves entanglement; the realignment part also detects some
states with a positive partial transpose, which the log negativity misses
(e.g. the 3x3 "Tiles" bound-entangled state). For regions use
`region_structure(..., quantity="concurrence_bound")`.

### Entanglement between regions

Split the network into regions (disjoint node sets; they need not cover the
graph) and evaluate $E_N$ — or the MI, or any function of the joint density
matrix — between every pair of regions, together with the entropy of each
region with the rest:

```python
G = nx.circulant_graph(16, [1, 7])                      # W(8,2)
regions = [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15]]
en, S = sn.region_structure_from_graph(G, regions)      # {(i, j): E_N}, {i: S(R_i)}
mi, _ = sn.region_structure_from_graph(G, regions, quantity="mi", entropies=False)
# neighbouring regions: E_N = 0.810, I = 1.877; opposite: E_N = 0.0002, I = 0.618

sn.draw_region_structure(G, regions, en, S, pos=pos)    # discs ~ S(R), lines ~ E_N
```

The strategy follows the other structure functions (one dense contraction,
or one network contraction per pair of regions, chosen by `dense_max_n`).
Each joint density matrix has $2^{|R_i|+|R_j|}$ rows, so
$|R_i|+|R_j|\le$ `max_sites` (default 12). Give `draw_region_structure` a
layout `pos` that follows the geometry of the graph: each region is drawn at
the mean position of its nodes.

## Geometry of the quantum tetrahedra

Each node is a quantum tetrahedron whose face normals are the SU(2) generators
$J_a$ of its legs. The geometric operators act on the node's intertwiner qubit:
the dihedral angles, $\cos\theta_{ab}=-J_a\cdot J_b/(j(j+1))$ (regular
tetrahedron: $1/3$), and the oriented volume $Q=J_a\cdot(J_b\times J_c)$ with
volume $V=\tfrac{\sqrt2}{3}\sqrt{|Q|}$. For $j=\tfrac12$, $|Q|$ is a multiple of
the identity, so $V$ is sharp; the orientation (sign of $Q$) is what correlates.

```python
geo = sn.geometric_structure_from_graph(G)            # adjacent pairs, invariants:
# {(a, b): {"shape_shape": [s1, s2], "volume_volume": ..., "mixed": ...}}
# K5: shape_shape = (2/7, 2/7), volume_volume = 1/7
sn.geometric_structure_from_graph(G, quantity="shape", symmetric=True)  # leading value
sn.node_geometry_structure(net, G)[0]                 # <cos theta_ab>, <Q>, <V> of node 0

slots = sn.link_slots(G)                              # node -> link in each leg slot
sn.dihedral_correlation(net, G, 0, ((0, 1), (0, 2)), 1, ((1, 0), (1, 2)))
# covariance of the angle between links (0,1),(0,2) at node 0 and (1,0),(1,2) at node 1

sn.cos_dihedral_operator(0, 1), sn.oriented_volume_operator(), sn.volume_operator()
```

The invariants (singular values of the shape-shape correlation block,
|orientation correlation|, norm of the mixed blocks) do not depend on the edge
order, so `symmetric=True` is exact for them; a specific dihedral angle or the
signed $Q$ correlation depends on the slot assignment (`link_slots`) and is
computed on the plain path. The operators accept other intertwiners, e.g.
`spinnet.engine.Wigner4j(1, 1, 1, 1).tensor_numeric()` with `two_j=2`.

Symmetry predicates (via `nauty`):

```python
sn.is_vertex_transitive(G), sn.is_edge_transitive(G)   # (True, True) for K5
```

## Lower-level control

Build the network for the flat state once and probe it directly:

```python
net = sn.flat_network(G)                    # quimb TensorNetwork for |Psi>, un-normalised

S01 = sn.entropy(net, [0, 1])               # S(rho_{01}), direct contraction
I   = sn.mutual_info(net, [0], [3])         # I(0:3)
rho = sn.partial_trace(net, keep=[0, 3])    # un-normalised RDM (trace = <Psi|Psi>)
```

When probing **many** subsystems of one small-$N$ state (e.g. a cheap filter
inside a scan over graphs), contract the state once and amortise it:

```python
psi = sn.contract_state(net)                # ONE 2^N contraction
S0  = sn.entropy_from_state(psi, [0])       # each further entropy ~ a trace
I   = (sn.entropy_from_state(psi, [0]) + sn.entropy_from_state(psi, [3])
       - sn.entropy_from_state(psi, [0, 3]))
```

This is what the `*_structure` functions do internally on their dense path;
the standalone `entropy`/`mutual_info` instead contract each RDM from the
network, which only pays off at large $N$ on low-treewidth graphs.

### Holonomies

`holonomy_network` puts an $SU(2)$ holonomy on any link. The key `(u, v)` (or
`(u, v, key)` for a MultiGraph) is the link oriented `u -> v`, with `h` acting
on the leg at `v` (link matrix `singlet @ h.T`); a key `(v, u)` contributes
`h^dagger`. Every function that takes a network accepts the result:

```python
import numpy as np

t = 0.7
h = np.array([[np.cos(t), -1j * np.sin(t)], [-1j * np.sin(t), np.cos(t)]])
G = nx.complete_graph(5)
net = sn.holonomy_network(G, {e: h for e in G.edges()})
mi = sn.mutual_information_structure(net, G)
# 0.2049 on the cycle 0-1-2-3-4-0, 0.1218 on the other edges
```

Use the plain functions here: the `*_symmetric` ones assume the flat state
(they would give 0.2049 on every edge) and warn for networks with holonomies.
A holonomy on a single link (identity elsewhere) only multiplies the state by
`tr(h)/2`, so it changes nothing after normalisation, and the state vanishes if
`tr(h) = 0`. A holonomy assignment whose state vanishes raises `ValueError` when
the network is contracted. Gauge transformations `h -> g_v h g_u^{-1}` leave the
state unchanged; they can set the holonomies on a spanning tree to the identity,
leaving $N+1$ links with holonomies.

Arbitrary link states go through `get_network` / `edges_to_pairs`:

```python
pairs = sn.edges_to_pairs(G.edges())
links = [sn.singlet() for _ in pairs]       # replace entries to change links
net = sn.get_network(links, pairs, sn.get_iota(), N=G.number_of_nodes())
```

## Tuning the computation

Both `mi_from_graph*` and `mutual_information_structure*` accept:

- `dense_max_n` (default `"auto"`): with the dense strategy the state is
  contracted **once** and every RDM is traced from it ($2^N$ memory); with the
  network strategy each RDM is contracted directly from the doubled network
  (treewidth-bounded, reaches large $N$ on low-treewidth graphs). `"auto"`
  uses dense for $N\le 20$, network for $N > 27$, and in between whichever
  the contraction costs predict to be faster. An integer uses dense exactly
  for $N\le$ `dense_max_n`: `dense_max_n=0` forces the network path, a
  smaller value limits memory on small machines.
- `optimize`: contraction path for the network path (default `'greedy'`; pass
  a `cotengra` optimizer for large, high-treewidth contractions).

## Visualisation and export

```python
mi = sn.mi_from_graph(G)
sn.draw_pair_structure(G, mi, scale=20)     # edge width ∝ MI
sn.draw_pair_structure(G, sn.concurrence_from_graph(G))   # or any pair quantity
print(sn.pair_stats(mi))                    # 'Mean: ... std: ...'
sn.pair_structure_to_json(mi, N=5, gi=0, quantity="mi")   # ./mi_graph_N5_index0.json
```

## Saving the density matrices for later

MI is only one thing the reduced density matrices know. Compute them once,
save them, and later ask any other question of the same state — expectation
values, correlators, purities — with no contraction at all:

```python
G   = nx.circulant_graph(16, [1, 7])        # W(8,2)
net = sn.flat_network(G)

rdms = sn.rdm_structure(net, G, full=True)  # {(v,): 2x2, (a,b): 4x4}, unit trace
sn.save_rdms("w82.npz", rdms, G=G, family="W(8,2)")   # 136 RDMs, 33 KiB
```

```python
rdms, meta = sn.load_rdms("w82.npz")        # later session
G = nx.from_graph6_bytes(meta["graph6"].encode())     # the graph comes along

sz = np.diag([1.0, -1.0])
sn.expect(rdms[(0,)], sz)                   # <sigma_z> on node 0
sn.expect(rdms[(0, 1)], np.kron(sz, sz))    # <sigma_z sigma_z> across an edge
np.trace(rdms[(0,)] @ rdms[(0,)]).real      # purity
sn.mi_from_rdms(rdms)                       # the whole MI structure, for free
```

### Long runs: checkpointing and resuming

Pass `save_path` and the RDMs are written to disk **as they are computed**,
every `checkpoint_every` pairs and once more on the way out — including when
the run is interrupted with Ctrl-C or dies with an error. Each write is atomic
(temporary file + `os.replace`), so the file on disk is never half-written: it
is always a complete, loadable set of RDMs, just of a subset of the pairs.

```python
rdms = sn.rdm_structure(net, G, full=True, save_path="w82.npz",
                        checkpoint_every=5)     # ^C-safe
```

```python
rdms, meta = sn.load_rdms("w82.npz")
meta["complete"], meta["n_pairs"]           # (False, 113) after an interrupt
sn.mi_from_rdms(rdms)                       # the pairs that did get computed
```

A partial file is self-consistent — the single-node RDMs of a pair are stored
with it — so everything (`mi_from_rdms`, `expect`, purities) works on what is
there. Re-running with the same `save_path` loads it and contracts **only the
missing pairs**:

```python
rdms = sn.rdm_structure(net, G, full=True, save_path="w82.npz")   # resumes
```

Resuming refuses a file belonging to a different graph (`ValueError`): the
qubit basis is defined relative to the graph, so RDMs of two graphs must not be
mixed. Pass `resume=False` to recompute from scratch, or `checkpoint_every=0`
to write only on exit.

### Symmetry-reduced sets: what a representative stands for

`symmetric=True` stores **one RDM per orbit** of $\mathrm{Aut}(\Gamma)$, with the
smallest node/pair of each orbit as representative. On a vertex- and
edge-transitive graph that is a single pair and its two endpoints — three
matrices for the whole state:

```python
G    = nx.circulant_graph(6, [1, 2])        # octahedron
reps = sn.rdm_structure(sn.flat_network(G), G, symmetric=True)
sorted(reps)                                # [(0,), (0, 1), (1,)]
```

Both endpoints are kept even when they lie in one node orbit: $I(a{:}b)$ needs
$S(a)$ *and* $S(b)$, and the two matrices are not equal (below). To find out
which stored RDM represents a given node or edge, and to get the MI of *every*
edge back out of the reduced set:

```python
om = sn.orbit_map(G, reps)                  # (v,)/(a,b) -> the key stored for it
om[(4,)], om[(2, 5)]                        # ((0,), (0, 1))

sn.mi_from_rdms(reps, G=G)                  # MI of all 12 edges, from 3 matrices
sn.mi_from_rdms(reps, G=G, full=True)       # (with a full=True reduced set)
```

!!! warning "Orbit representatives are not the same matrix"
    `rdm_structure(..., symmetric=True)` contracts one RDM per orbit of
    $\mathrm{Aut}(\Gamma)$ and returns *only those representatives*. That is
    exact for anything spectral (entropy, MI, purity), because an omitted RDM
    is **unitarily equivalent** to its representative — but it is not the same
    matrix, so it gives the wrong answer for the expectation value of a
    specific operator elsewhere in the orbit. For
    expectation values everywhere, use the default `symmetric=False`.

## Conventions

- Nodes are labelled `0..N-1`; the qubit index of node `i` is the open tensor
  index `k{i}`. Leg index = `4*node + slot`, slots assigned in edge-list order
  (`edges_to_pairs`).
- Every link carries the singlet $(|01\rangle - |10\rangle)/\sqrt{2}$, or
  `singlet @ h.T` with a holonomy `h` on the link `u -> v` (acting at `v`); the
  bundled 4-valent $j=1/2$ intertwiner basis is orthonormal.
- Entropies/MI are in **bits** (base-2 logarithms) by default.
- Stored RDMs have unit trace; a pair RDM $\rho_{ab}$ is ordered with the
  **lower node label first** (row index $2 i_a + i_b$). The qubit basis is the
  intertwiner basis fixed by `get_iota()` *together with* the node's leg order,
  so it is only defined relative to the graph's edge list — save the graph with
  the matrices.

## The general engine

The symbolic+numeric engine for **arbitrary spins** (with holonomies; Wigner 4j
intertwiners, $SU(2)$ holonomy tensors, `SpinNetwork`) lives in
`spinnet.engine` and requires the `engine` extra (sympy). It is not
imported by `import spinnet` by default.

## Compiling to a quantum circuit

The same states can be compiled into a circuit: one gate block per node, taken
in a topological order, followed by postselection of the auxiliary wires on
`|0>`. This needs PennyLane (`pip install "spinnet[circuits]"`).

```python
import networkx as nx
import spinnet as sn

G = nx.complete_graph(5)
spec = sn.build_circuit(G)          # order defaults to min_width_order(G)

spec["n_wires"]                     # 12 qubits
"".join(spec["types"][v] for v in spec["order"])   # 'ABCDE'
state, p = sn.projected_state(spec) # p = 0.097222, the postselection probability
```

`sn.circuit_state(G)` wraps that up and returns the postselected state as an
array of shape `(2,)*N` **indexed by node label**, so it can be compared with
`contract_state(flat_network(G))` directly. With
`pairs=sn.edges_to_pairs(G.edges())` it is the same vector, up to a global
sign; without it, the same state in another intertwiner basis on each node
(see the warning below).

Choosing the order is a genuine trade-off: qubits cost shots exponentially
(`p` halves per surplus qubit), depth costs coherence.

```python
for name, order in (("min width", sn.min_width_order(G)),
                    ("trade-off", sn.pareto_order(G, 0.3)),
                    ("min depth", sn.min_depth_order(G))):
    m = sn.metrics(G, order)
    print(name, m["qubits"], sn.circuit_depth(G, order), m["relative_shots"])
```

`metrics` needs no PennyLane, so orderings can be explored on a machine without
a simulator; only `build_circuit`, `projected_state`, `circuit_state` and
`circuit_depth` import it.

!!! warning "Leg slots of the circuit"
    Each block takes its incoming links in fixed slots, so by default the
    slots follow from the topological order and in general match no ordering
    of an edge list. `build_circuit` reports them as `spec["pairs"]`, in the
    format of `edges_to_pairs`. The state is the same one `flat_network(G)`
    builds, but in a different intertwiner basis on each node qubit: the two
    state vectors are related by local unitaries and generally have fidelity
    well below 1, while every MI agrees to machine precision. To get the
    vector of `flat_network(G)` itself (up to a global sign), pass
    `pairs=sn.edges_to_pairs(G.edges())`; any other slot assignment works the
    same way. This appends one one-qubit gate per node (`spec["slot_gates"]`)
    and changes neither the qubit count nor the postselection probability.

Non-trivial holonomies go in as `build_circuit(G, holonomies={(u, v): U})`,
with `U` acting on the leg at the target node `v` of the link `u -> v`; where
the topological order reverses a link the inverse is inserted automatically.
