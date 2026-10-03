# spinnet-mi

Exact **intertwiner mutual information** of flat spin-network states in loop
quantum gravity, computed by tensor-network contraction with an optional
**graph-symmetry (automorphism-orbit) reduction**.

## Physics setting

Every closed, 4-valent, simple graph whose links carry the fundamental $SU(2)$
representation ($j=1/2$) with trivial holonomy — the *flat sector* — maps to a
pure state of $N$ qubits, one per node (the 2-dimensional intertwiner space of
a 4-valent $j=1/2$ vertex). The pairwise mutual information between nodes is
the gauge-invariant *intertwiner* MI, a basis-independent probe of the state's
correlation structure. This library is the numerical companion of the paper
*"Mutual-information structure of flat spin-network states and graph
symmetry"* (Czelusta, in preparation) and reproduces all of its numerics.

## Method (what makes it scale)

- **No dense $2^N$ state needed.** Reduced density matrices are contracted
  *directly from the tensor network* (a doubled ket–bra network); the cost is
  set by the graph's treewidth, not by $2^N$. Low-treewidth families (rings,
  wreath graphs $W(n,2)$, tori $T_{n,n}$) reach high $N$ in seconds.
- **Hybrid strategy.** For $N \le 27$ (configurable) the state *is* contracted
  once and every RDM is a cheap trace against it — much faster when computing
  the full MI structure of small/medium graphs.
- **Symmetry reduction.** Reduced states on automorphism-equivalent node sets
  are unitarily equivalent, so entropies are constant on orbits of
  $\mathrm{Aut}(\Gamma)$: the `*_symmetric` functions compute **one RDM per
  pair-orbit** (found via `nauty`) and broadcast — $O(\#\text{orbits})$
  contractions, i.e. $O(1)$ on vertex-/edge-transitive graphs. Exact, and it
  degrades gracefully to the plain scan for asymmetric graphs.
- **Pair RDMs only.** The single-node states are never contracted separately:
  $\rho_a = \mathrm{Tr}_b\,\rho_{ab}$ is a trace of a $4\times4$ matrix. That
  removes $N$ (resp. one per node-orbit) contractions — up to $2\times$ faster
  on a vertex- and edge-transitive graph, where the whole MI structure is now a
  **single** contraction.

The two pipelines (plain and symmetry-reduced) are independent and agree to
machine precision — a built-in cross-check of both the code and the
automorphism-covariance proposition behind the reduction.

## Install

```bash
pip install .            # core: numpy, networkx, quimb, pynauty
pip install .[engine]    # + sympy: general engine (arbitrary spins/holonomies)
pip install .[viz]       # + matplotlib: drawing MI structures
pip install .[circuits]  # + pennylane: compiling networks to circuits
```

`pynauty` compiles a C extension; it needs a C compiler if no wheel matches
your platform.

### macOS notes

- The `numba>=0.61` floor in the dependencies is load-bearing: without it,
  resolvers that pick the newest numpy backtrack into ancient
  `numba 0.53` / `llvmlite 0.36`, which cannot build on any recent Python
  ("Cannot install on Python version 3.13.x; only versions >=3.6,<3.10 are
  supported"). Apple Silicon with a native (arm64) Python then installs from
  wheels throughout.
- **Intel Macs** (or an x86_64 Python under Rosetta — check with
  `python -c "import platform; print(platform.machine())"`): numba/llvmlite
  stopped shipping Intel macOS wheels after llvmlite 0.45 / numba 0.62.
  Constrain `llvmlite<0.46` (e.g. `uv add "llvmlite<0.46"` or a pip
  constraints file); the resolver then selects
  `llvmlite 0.45.x + numba 0.62.x + numpy 2.3.x`, all available as Intel
  wheels for Python up to 3.13. Alternatively use conda-forge, which still
  builds numba for Intel macOS.

## Quick start

```python
import networkx as nx
import spinnet_mi as sm

G = nx.circulant_graph(12, [1, 5])          # wreath graph W(6,2), 4-regular

mi_edges = sm.mi_from_graph(G)              # edge MI, plain scan
mi_sym   = sm.mi_from_graph_symmetric(G)    # same values, orbit-reduced
mi_full  = sm.mi_from_graph(G, full=True)   # all node pairs

sm.is_vertex_transitive(G), sm.is_edge_transitive(G)   # (True, True)
```

Lower-level control (custom link states, standalone entropies):

```python
net = sm.flat_network(G)                    # quimb TensorNetwork for |Psi>
S01 = sm.entropy(net, [0, 1])               # S(rho_{01}), direct contraction
I = sm.mutual_info(net, [0], [6])           # I(0:6)
rho = sm.partial_trace(net, keep=[0, 6])    # un-normalised RDM
```

Save the reduced density matrices themselves and reuse them for anything else
(expectation values, correlators, purities) without contracting again:

```python
rdms = sm.rdm_structure(net, G, full=True)  # {(v,): 2x2, (a,b): 4x4}, unit trace
sm.save_rdms("w62.npz", rdms, G=G)

rdms, meta = sm.load_rdms("w62.npz")        # later session
sz = np.diag([1.0, -1.0])
sm.expect(rdms[(0,)], sz)                   # <sigma_z> on node 0
sm.expect(rdms[(0, 1)], np.kron(sz, sz))    # <sigma_z sigma_z> across an edge
sm.mi_from_rdms(rdms)                       # the MI structure, for free
```

For a long run, `save_path` checkpoints the RDMs as they are computed (atomic
writes, so the file is always valid — a partial set of RDMs after a Ctrl-C, not
a corrupt file) and a re-run with the same path resumes it, contracting only
the missing pairs:

```python
rdms = sm.rdm_structure(net, G, full=True, save_path="w62.npz",
                        checkpoint_every=5)
_, meta = sm.load_rdms("w62.npz")           # meta["complete"], meta["n_pairs"]
```

Note that `rdm_structure(..., symmetric=True)` returns *orbit representatives
only* — on a vertex- and edge-transitive graph, one pair `(0, 1)` and its two
endpoints. An omitted RDM is unitarily equivalent to its representative (same
spectrum, same entropy) but **not the same matrix**, so representatives are
valid for spectral quantities and wrong for the expectation value of a
specific operator elsewhere in the orbit. `sm.orbit_map(G, rdms)` says which
representative stands for which node/edge, and `sm.mi_from_rdms(rdms, G=G)`
expands the reduced set to the MI of every edge.

The general symbolic+numeric engine for **arbitrary spins and holonomies**
(Wigner 4j intertwiners, $SU(2)$ holonomy tensors, `SpinNetwork`) lives in
`spinnet_mi.engine` (requires the `engine` extra).

### Compiling to a quantum circuit

`spinnet_mi.circuits` compiles a graph into a circuit: one gate block per node
along a topological order, chosen by the node's in-degree, then postselection
of the auxiliary wires on `|0>`. Needs the `circuits` extra (PennyLane).

```python
spec = sm.build_circuit(G)                  # default order: min_width_order(G)
spec["n_wires"]                             # 12 qubits for K5
state, p = sm.projected_state(spec)         # p = 0.097222
psi = sm.circuit_state(G)                   # same state, indexed by node label
```

Qubit count and depth trade off against each other — `p` halves per surplus
qubit, so shots double — and `sm.metrics`, `sm.min_width_order`,
`sm.min_depth_order` and `sm.pareto_order` explore that without needing
PennyLane installed.

> **The circuit's leg pairing is an output.** Blocks B and D consume their
> incoming links in an interleaved slot order that no edge-list ordering can
> reproduce, so `build_circuit` assigns the slots and reports them as
> `spec["pairs"]`. That is the same physical state `flat_network(G)` builds,
> but in a different local basis per node: the vectors differ by local
> unitaries (fidelity generally well below 1) while every MI agrees to machine
> precision. Use `get_network(..., spec["pairs"], ...)` to compare vectors.

## Conventions

- Nodes are labelled `0..N-1`; qubit index of node `i` is the open tensor index
  `k{i}`. Leg index = `4*node + slot`, slots assigned in edge-list order
  (`edges_to_pairs`).
- Every link carries the singlet `(|01> - |10>)/sqrt(2)`; the bundled
  4-valent $j=1/2$ intertwiner basis is orthonormal.
- Entropies/MI are in **bits** (base-2 logarithms) by default.
- A holonomy `{(u, v): U}` passed to `build_circuit` acts on the leg at the
  **target** node `v`; the equivalent link matrix is `singlet @ U.T`.
- Stored RDMs have unit trace; a pair RDM is ordered with the **lower node
  label first**. The qubit basis depends on the node's leg order, hence on the
  graph's edge list — save the graph together with the matrices.

## Documentation

MkDocs site (guide + full API reference generated from the docstrings):

```bash
pip install .[docs]
mkdocs serve      # live preview at http://127.0.0.1:8000
mkdocs build      # static site in site/
```

## Tests

```bash
python tests/test_mi.py      # or: pytest tests/
```

The regression suite checks, among other things, that the plain and
symmetry-reduced pipelines agree to machine precision and that $K_5$ carries
the known uniform edge MI $I = 0.122613$ bits.

## License

TODO: choose a license before publishing (MIT suggested).
