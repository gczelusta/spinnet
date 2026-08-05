# Quick start

## Edge MI of a flat spin-network state

The highest-level entry points take a `networkx` graph (closed, 4-regular,
simple, nodes labelled `0..N-1`) and return `{(u, v): MI}` in **bits**:

```python
import networkx as nx
import spinnet_mi as sm

G = nx.complete_graph(5)                    # K5 is 4-regular

mi = sm.mi_from_graph(G)                    # MI on the edges of G
# {(0, 1): 0.12261..., (0, 2): 0.12261..., ...}

mi_full = sm.mi_from_graph(G, full=True)    # MI on ALL node pairs
```

For symmetric graphs, the orbit-reduced variant returns identical values with
$O(\#\text{orbits})$ contractions instead of one per node and edge:

```python
mi_sym = sm.mi_from_graph_symmetric(G)      # same numbers, far fewer RDMs
```

Symmetry predicates (via `nauty`):

```python
sm.is_vertex_transitive(G), sm.is_edge_transitive(G)   # (True, True) for K5
```

## Lower-level control

Build the network for the flat state once and probe it directly:

```python
net = sm.flat_network(G)                    # quimb TensorNetwork for |Psi>, un-normalised

S01 = sm.entropy(net, [0, 1])               # S(rho_{01}), direct contraction
I   = sm.mutual_info(net, [0], [3])         # I(0:3)
rho = sm.partial_trace(net, keep=[0, 3])    # un-normalised RDM (trace = <Psi|Psi>)
```

When probing **many** subsystems of one small-$N$ state (e.g. a cheap filter
inside a scan over graphs), contract the state once and amortise it:

```python
psi = sm.contract_state(net)                # ONE 2^N contraction
S0  = sm.entropy_from_state(psi, [0])       # each further entropy ~ a trace
I   = (sm.entropy_from_state(psi, [0]) + sm.entropy_from_state(psi, [3])
       - sm.entropy_from_state(psi, [0, 3]))
```

This is what the `*_structure` functions do internally below `dense_max_n`;
the standalone `entropy`/`mutual_info` instead contract each RDM from the
network, which only pays off at large $N$ on low-treewidth graphs.

Custom link states (departing from the flat sector) go through
`get_network` / `edges_to_pairs`:

```python
pairs = sm.edges_to_pairs(G.edges())
links = [sm.singlet() for _ in pairs]       # replace entries to perturb links
net = sm.get_network(links, pairs, sm.get_iota(), N=G.number_of_nodes())
```

## Tuning the computation

Both `mi_from_graph*` and `mutual_information_structure*` accept:

- `dense_max_n` (default 27): up to this $N$ the state is contracted **once**
  and every RDM is traced from the dense tensor (fast, $2^N$ memory).
  Above it, each RDM is contracted directly from the
  doubled network (treewidth-bounded, reaches large $N$ on low-treewidth
  graphs). Set `dense_max_n=0` to force the network path.
- `optimize`: contraction path for the network path (default `'greedy'`; pass
  a `cotengra` optimizer for large, high-treewidth contractions).

## Visualisation and export

```python
mi = sm.mi_from_graph(G)
sm.draw_mi_graph(G, mi, scale=20)           # edge width ∝ MI (needs [viz])
print(sm.stats_of_mi(mi))                   # 'Mean: ... std: ...'
sm.mi_to_json(mi, N=5, gi=0)                # ./mi_graph_N5_index0.json
```

## Conventions

- Nodes are labelled `0..N-1`; the qubit index of node `i` is the open tensor
  index `k{i}`. Leg index = `4*node + slot`, slots assigned in edge-list order
  (`edges_to_pairs`).
- Every link carries the singlet $(|01\rangle - |10\rangle)/\sqrt{2}$; the
  bundled 4-valent $j=1/2$ intertwiner basis is orthonormal.
- Entropies/MI are in **bits** (base-2 logarithms) by default.

## The general engine

The symbolic+numeric engine for **arbitrary spins and holonomies** (Wigner 4j
intertwiners, $SU(2)$ holonomy tensors, `SpinNetwork`) lives in
`spinnet_mi.engine` and requires the `engine` extra (sympy). It is not
imported by `import spinnet_mi` by default.
