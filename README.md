# spinnet

[![Docs](https://img.shields.io/badge/docs-gczelusta.github.io%2Fspinnet-blue)](https://gczelusta.github.io/spinnet/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25384847.svg)](https://doi.org/10.5281/zenodo.25384847)

Exact **quantum-information and quantum-geometry structure** of
spin-network states in loop quantum gravity (intertwiner mutual information,
entanglement, correlations of the quantum tetrahedra), computed from exact
reduced density matrices by tensor-network contraction with an optional
**graph-symmetry (automorphism-orbit) reduction**.

## Physics setting

Every closed, 4-valent graph (simple, or with parallel links and self-loops)
whose links carry the fundamental $SU(2)$ representation ($j=1/2$) maps to a
pure state of $N$ qubits, one per node (the 2-dimensional intertwiner space of
a 4-valent $j=1/2$ vertex). The default is the *flat* state, with trivial
holonomy on every link; `holonomy_network` puts arbitrary $SU(2)$ holonomies
on the links, and every function that takes a network accepts it (the
symmetry reduction assumes the flat state, see below). The pairwise mutual information between nodes is
the gauge-invariant *intertwiner* MI, a basis-independent probe of the state's
correlation structure.

## Method (what makes it scale)

- **No dense $2^N$ state needed.** Reduced density matrices are contracted
  *directly from the tensor network* (a doubled ket–bra network); the cost is
  set by the graph's treewidth, not by $2^N$. Low-treewidth families (rings,
  wreath graphs $W(n,2)$, tori $T_{n,n}$) reach high $N$ in seconds.
- **Hybrid strategy.** Many RDMs of one state are computed in one of two
  exact ways: contract the state once into a dense $2^N$ tensor and trace
  every RDM from it, or contract each RDM directly from the network. The
  default `dense_max_n="auto"` chooses per call: dense for $N \le 20$,
  network for $N > 27$ (to bound memory: the dense state alone would need at
  least 2 GiB), and in between whichever the greedy contraction costs of the requested RDMs
  predict to be faster. An integer `dense_max_n` sets a fixed cutoff instead
  (`0` forces the network path).
- **Symmetry reduction.** Reduced states on automorphism-equivalent node sets
  are unitarily equivalent, so entropies are constant on orbits of
  $\mathrm{Aut}(\Gamma)$: the `*_symmetric` functions compute **one RDM per
  pair-orbit** (found via `nauty`) and broadcast — $`O(\#\text{orbits})`$
  contractions; the edge structure needs one per edge orbit, i.e. a single
  contraction on any edge-transitive graph, vertex-transitive or not. Exact,
  and it degrades gracefully to the plain scan for asymmetric graphs.
- **Pair RDMs only.** The single-node states are never contracted separately:
  $`\rho_a = \mathrm{Tr}_b\,\rho_{ab}`$ is a trace of a $4\times4$ matrix. That
  removes $N$ (resp. one per node orbit) contractions; on an edge-transitive
  graph the whole edge MI structure is now a **single** contraction (instead
  of two, or three when the graph is not vertex-transitive).

The two pipelines (plain and symmetry-reduced) are independent and agree to
machine precision — a built-in cross-check of both the code and the
automorphism-covariance proposition behind the reduction.

## Install

```bash
pip install .            # core: numpy, networkx, quimb, pynauty, matplotlib -- MI/RDM numerics and drawing
pip install .[engine]    # + sympy: general engine (arbitrary spins/holonomies)
pip install .[circuits]  # + pennylane: compiling networks to circuits
pip install .[kahypar]   # + kahypar: better cotengra paths for large, high-treewidth networks
pip install .[all]       # all of the above
```

### Platform notes

- **A C compiler for `pynauty`.** `pynauty` (the `nauty` bindings, a core
  dependency) publishes a binary wheel only for CPython 3.12 on x86_64 Linux
  with glibc ≥ 2.39. Everywhere else, including every Mac, pip or uv builds
  it from source, which needs a C compiler and `make`: on macOS the Xcode
  Command Line Tools (`xcode-select --install`), on Debian/Ubuntu
  `sudo apt install build-essential`. `pynauty` supports only Linux and
  other Unix systems; on Windows, use WSL.
- **Intel Macs** (or an x86_64 Python under Rosetta;
  `python -c "import platform; print(platform.machine())"` prints `x86_64`
  there and `arm64` on Apple Silicon). `quimb` needs `numba`, and
  `numba`/`llvmlite` stopped publishing Intel macOS wheels after numba 0.62
  and llvmlite 0.45. Without a constraint the installer takes the newest
  release and tries to build `llvmlite` from source, which fails unless a
  matching LLVM is installed. Use Python ≤ 3.13 and pin `llvmlite<0.46`:
  `pip install "llvmlite<0.46" .`, or `uv add "llvmlite<0.46"` in a uv
  project. The resolver then picks numba 0.62.x, llvmlite 0.45.x and
  numpy 2.3.x, all with Intel wheels. Alternatively, install numba from
  conda-forge, which still builds it for Intel macOS. Apple Silicon needs
  nothing special.

## Quick start

```python
import networkx as nx
import spinnet as sn

G = nx.circulant_graph(12, [1, 5])          # wreath graph W(6,2), 4-regular

mi_edges = sn.mi_from_graph(G)              # edge MI, plain scan
mi_sym   = sn.mi_from_graph_symmetric(G)    # same values, orbit-reduced
mi_full  = sn.mi_from_graph(G, full=True)   # all node pairs

sn.is_vertex_transitive(G), sn.is_edge_transitive(G)   # (True, True)

conc = sn.concurrence_from_graph(G)         # entanglement of node pairs (Wootters
                                            # concurrence), same API as the MI functions
en = sn.log_negativity(sn.flat_network(G), [0], [1, 2])   # entanglement between groups
en_r, S_r = sn.region_structure_from_graph(G, [[0], [1, 2], [3, 4]])  # ... between regions
geo = sn.geometric_structure_from_graph(G)  # correlations of dihedral angles and volumes
```

Named graphs are built in, with fixed labellings and edge orders:

```python
sn.k5(), sn.octahedron(), sn.k44(), sn.folkman(), sn.doyle_holt(), sn.dipole()
sn.wreath(6), sn.torus(4, 4), sn.circulant(10, (1, 2))   # W(6,2), T(4,4), Ci10(1,2)
sn.named_graph("K_{4,4}"), sn.named_graph("T(5,5)")      # look up by name
sn.standard_graphs()                                     # the survey collection, N <= 25
```

Lower-level control (custom link states, standalone entropies):

```python
net = sn.flat_network(G)                    # quimb TensorNetwork for |Psi>
S01 = sn.entropy(net, [0, 1])               # S(rho_{01}), direct contraction
I = sn.mutual_info(net, [0], [6])           # I(0:6)
rho = sn.partial_trace(net, keep=[0, 6])    # un-normalised RDM
```

Save the reduced density matrices themselves and reuse them for anything else
(expectation values, correlators, purities) without contracting again:

```python
rdms = sn.rdm_structure(net, G, full=True)  # {(v,): 2x2, (a,b): 4x4}, unit trace
sn.save_rdms("w62.npz", rdms, G=G)

rdms, meta = sn.load_rdms("w62.npz")        # later session
sz = np.diag([1.0, -1.0])
sn.expect(rdms[(0,)], sz)                   # <sigma_z> on node 0
sn.expect(rdms[(0, 1)], np.kron(sz, sz))    # <sigma_z sigma_z> across an edge
sn.mi_from_rdms(rdms)                       # the MI structure, for free
```

For a long run, `save_path` checkpoints the RDMs as they are computed (atomic
writes, so the file is always valid — a partial set of RDMs after a Ctrl-C, not
a corrupt file) and a re-run with the same path resumes it, contracting only
the missing pairs:

```python
rdms = sn.rdm_structure(net, G, full=True, save_path="w62.npz",
                        checkpoint_every=5)
_, meta = sn.load_rdms("w62.npz")           # meta["complete"], meta["n_pairs"]
```

Note that `rdm_structure(..., symmetric=True)` returns *orbit representatives
only* — on an edge-transitive graph, one pair `(0, 1)` and its two
endpoints. An omitted RDM is unitarily equivalent to its representative (same
spectrum, same entropy) but **not the same matrix**, so representatives are
valid for spectral quantities and wrong for the expectation value of a
specific operator elsewhere in the orbit. `sn.orbit_map(G, rdms)` says which
representative stands for which node/edge, and `sn.mi_from_rdms(rdms, G=G)`
expands the reduced set to the MI of every edge.

### Holonomies

`holonomy_network(G, holonomies)` builds the state with an $SU(2)$ holonomy on
any link: the key `(u, v)` (or `(u, v, key)` for a MultiGraph) is the link
oriented `u -> v`, and `h` acts on the leg at `v`, so the link matrix is
`singlet @ h.T`; a key given as `(v, u)` contributes `h^dagger`. This is the
convention of `build_circuit` and of the engine's `Holonomy`.

```python
import numpy as np

t = 0.7
h = np.array([[np.cos(t), -1j * np.sin(t)], [-1j * np.sin(t), np.cos(t)]])
G = nx.complete_graph(5)
net = sn.holonomy_network(G, {e: h for e in G.edges()})
mi = sn.mutual_information_structure(net, G)   # plain path
# 0.2049 on the cycle 0-1-2-3-4-0, 0.1218 on the other edges
```

- **Use the plain functions.** The `*_symmetric` functions take the
  automorphisms of the bare graph, which are a symmetry of the flat state but
  not, in general, of a state with holonomies (here they would return 0.2049
  on every edge). They warn when given a network with holonomies.
- **Gauge.** `h -> g_v h g_u^{-1}` leaves the state unchanged. It can set the
  holonomies on a spanning tree to the identity (changing the others), leaving
  $N+1$ of the $2N$ links with holonomies.
- **A single holonomy only rescales.** With the identity on every other link, a
  holonomy `h` on one link (simple, parallel or self-loop) multiplies the state
  by `tr(h)/2`: it changes nothing after normalisation, and the state vanishes
  when `tr(h) = 0`.
- **Vanishing states.** Some holonomies make the state vanish (the dipole with
  `i sigma_z` on one link). Contracting such a network raises `ValueError`
  instead of normalising round-off noise: the norm is compared with that of
  the flat state on the same graph (one extra contraction, only for networks
  with holonomies).

The general symbolic+numeric engine for **arbitrary spins** (with holonomies;
Wigner 4j intertwiners, $SU(2)$ holonomy tensors, `SpinNetwork`) lives in
`spinnet.engine` (requires the `engine` extra); it builds dense state vectors,
so it is limited to small graphs.

### Compiling to a quantum circuit

`spinnet.circuits` compiles a graph into a circuit: one gate block per node
along a topological order, chosen by the node's in-degree, then postselection
of the auxiliary wires on `|0>`. Needs the `circuits` extra (PennyLane).

```python
spec = sn.build_circuit(G)                  # default order: min_width_order(G)
spec["n_wires"]                             # 12 qubits for K5
state, p = sn.projected_state(spec)         # p = 0.097222
psi = sn.circuit_state(G)                   # same state, indexed by node label
psi = sn.circuit_state(G, pairs=sn.edges_to_pairs(G.edges()))
                                            # the vector of flat_network(G)
```

Qubit count and depth trade off against each other — `p` halves per surplus
qubit, so shots double — and `sn.metrics`, `sn.min_width_order`,
`sn.min_depth_order` and `sn.pareto_order` explore that without needing
PennyLane installed.

> **Leg slots of the circuit.** Each block takes its incoming links in fixed
> slots, so by default the slots follow from the topological order and in
> general match no edge-list ordering; `build_circuit` reports them as
> `spec["pairs"]`. That is the same physical state `flat_network(G)` builds,
> but in a different intertwiner basis per node: the vectors differ by local
> unitaries (fidelity generally well below 1) while every MI agrees to machine
> precision. Pass `pairs=sn.edges_to_pairs(G.edges())` (or any other slots) to
> prepare exactly the vector of `flat_network(G)`, up to a global sign: this
> appends one one-qubit gate per node and keeps the qubit count and the
> postselection probability.

## Conventions

- Nodes are labelled `0..N-1`; qubit index of node `i` is the open tensor index
  `k{i}`. Leg index = `4*node + slot`, slots assigned in edge-list order
  (`edges_to_pairs`).
- Graphs may be simple (`nx.Graph`) or multigraphs (`nx.MultiGraph`) with
  parallel links and self-loops; every node must be 4-valent (a self-loop counts
  twice). Graphs must be closed: open spin networks, with links that have a free
  end, are not supported, and every builder raises `ValueError` for them. A
  self-loop occupies two slots of its node. MI and RDMs are reported for pairs
  of *distinct* nodes, each pair once however many links join it
  (`adjacent_pairs`); symmetry reduction uses the automorphisms of the
  multigraph (they must preserve link multiplicities and loops). RDM files store
  a simple graph as graph6 and a multigraph as its link list. The circuit
  compiler accepts parallel links and self-loops: a self-loop is prepared as a
  singlet on two fresh wires that enter its node's block as incoming legs.
- Every link carries the singlet `(|01> - |10>)/sqrt(2)`; the bundled
  4-valent $j=1/2$ intertwiner basis is orthonormal.
- Entropies/MI are in **bits** (base-2 logarithms) by default.
- A holonomy `{(u, v): U}` passed to `holonomy_network` or `build_circuit`
  acts on the leg at the **target** node `v`; the equivalent link matrix is
  `singlet @ U.T`.
- Stored RDMs have unit trace; a pair RDM is ordered with the **lower node
  label first**. The qubit basis depends on the node's leg order, hence on the
  graph's edge list — save the graph together with the matrices.

## Package layout

```
spinnet/
├── README.md                this file
├── LICENSE                  MIT license
├── CITATION.cff             how to cite the software
├── pyproject.toml           package metadata, dependencies and extras
├── src/spinnet/             the library
│   ├── tensors.py           intertwiner tensor (bundled) and link singlet
│   ├── graphs.py            named graphs: K5, K44, Folkman, Doyle-Holt, wreaths, tori, ...
│   ├── network.py           conventions, network construction, contraction, RDMs
│   ├── entropy.py           entropies, MI, MI structures (dense-once / per-RDM)
│   ├── symmetry.py          nauty automorphisms, transitivity, orbit-reduced MI
│   ├── rdms.py              RDMs as data: save/load, checkpoints, orbit maps
│   ├── entanglement.py      concurrence, log-negativity, concurrence bounds, regions
│   ├── geometry.py          quantum-tetrahedron geometry: dihedral angles, volume, correlations
│   ├── viz.py               drawing and JSON export
│   ├── circuits.py          compilation into quantum circuits, orderings, costs
│   ├── blocks.py            PennyLane gate blocks A-E
│   ├── engine.py            symbolic engine: arbitrary spins and holonomies
│   └── data/iota_spin_12.npy   the j=1/2 four-valent intertwiner (256 bytes)
├── tests/test_mi.py         regression tests (python tests/test_mi.py or pytest)
├── testrun/                 CPC test run: input graphs, program, reference output
├── benchmarks/              scaling and orbit benchmarks, paper-asset generator
├── examples/                runnable examples
├── docs/, mkdocs.yml        user manual (MkDocs: guide + API reference)
└── make_submission_archive.sh   builds the archive for the CPC Program Library
```

## Test run

A comprehensive test run with sample input and reference output (seven graphs
covering every symmetry type, both MI pipelines, both contraction strategies,
RDM storage, the geometry of the quantum tetrahedra, holonomies on the network
path, the circuit compiler and the symbolic engine):

```bash
pip install ".[engine,circuits]"
python testrun/run_testrun.py --check     # ~20 s; exit status 0 = identical
```

The report goes to stdout and is compared line by line with
`testrun/expected_output.txt` (values rounded to 1e-6, checks as PASS/FAIL at
1e-10, so it is identical across platforms); wall times go to stderr.

## Benchmarks

```bash
python benchmarks/bench_scaling.py --profile quick   # laptop, minutes
python benchmarks/bench_scaling.py --profile long    # desktop, a few hours, >= 24 GiB RAM
python benchmarks/bench_scaling.py --profile full    # workstation, hours, >= 32 GiB RAM
python benchmarks/bench_orbits.py --graph-dir .. --nmax 12
python benchmarks/make_paper_assets.py               # figures + numbers for the paper
```

Profiles `small` / `quick` / `long` / `full` differ in sizes and memory caps; dense
states at N >= 22 and T(5,5) on the network path freeze a 4 GiB machine. The
`long` profile (random graphs to N = 32 with five seeds, where the per-RDM
network path overtakes the dense one) runs every call in a worker process that
is killed after a time or memory limit, and skips graphs whose contraction width
exceeds a cap. An interrupted run continues with `--resume`; `--resume
--methods dense auto` reruns only those methods on the existing records.
`benchmarks/calibrate_auto.py` refits the constants of the default
`dense_max_n="auto"` rule (dense or network per graph, from contraction costs)
against a results file and reports how often it picks the faster path.

## Documentation

MkDocs site (guide + full API reference generated from the docstrings),
published at <https://gczelusta.github.io/spinnet/>. It is rebuilt and
deployed by GitHub Actions on every push to `main`.

To build it locally: the docs toolchain is a development dependency group (PEP 735), not a
user-facing extra:

```bash
uv sync --group docs            # or: pip install --group docs   (pip >= 25.1)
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

## Citing

If you use spinnet, please cite the software (see `CITATION.cff`) and the
accompanying papers (in preparation). The software is archived on Zenodo:

- all versions (resolves to the latest): [doi:10.5281/zenodo.25384847](https://doi.org/10.5281/zenodo.25384847)
- v0.1.0: [doi:10.5281/zenodo.25384849](https://doi.org/10.5281/zenodo.25384849)
- v0.1.1: [doi:10.5281/zenodo.25390182](https://doi.org/10.5281/zenodo.25390182)

To make results reproducible, cite the DOI of the version you used.

## License

spinnet is released under the MIT license; see [`LICENSE`](LICENSE). This
covers everything in this repository, including the bundled intertwiner data
`src/spinnet/data/iota_spin_12.npy`, the test-run input and reference output,
the documentation, the examples and the benchmarks.

### Third-party licenses

spinnet does not include or redistribute any third-party code. Its
dependencies are installed separately and keep their own licenses:

| Package | Needed for | License |
|---|---|---|
| numpy, networkx, numba | core | BSD |
| quimb | core | Apache-2.0 |
| matplotlib | core | PSF-based (matplotlib license) |
| **pynauty** | core (graph automorphisms) | **GPL-3.0-or-later** |
| sympy | `engine` extra | BSD |
| pennylane | `circuits` extra | Apache-2.0 |
| **kahypar** | `kahypar` extra | **GPL-3.0-or-later** |
| pytest, mkdocs-material, mkdocstrings | development only | MIT / ISC |

pynauty wraps Brendan McKay's nauty, which has its own license terms (see
the [nauty website](https://pallini.di.uniroma1.it/)).

Two dependencies, pynauty and the optional kahypar, are GPL-licensed. Using
spinnet together with them does not change the license of spinnet's own
files, which stay MIT. If you redistribute spinnet bundled with pynauty or
kahypar, for example as a container image, a frozen executable or a software
capsule, that combined distribution must comply with the GPL.
