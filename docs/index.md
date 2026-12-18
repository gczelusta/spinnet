# spinnet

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

## What makes it scale

- **No dense $2^N$ state needed.** Reduced density matrices are contracted
  *directly from the tensor network* (a doubled ket–bra network); the cost is
  set by the graph's treewidth, not by $2^N$.
  <!-- Low-treewidth families (rings, wreath graphs $W(n,2)$, tori $T_{n,n}$) reach $N \approx 30$–$40$. -->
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
  pair-orbit** (found via `nauty`) and broadcast — $O(\#\text{orbits})$
  contractions; the edge structure needs one per edge orbit, i.e. a single
  contraction on any edge-transitive graph, vertex-transitive or not.
- **Pair RDMs only.** The single-node states are never contracted separately:
  $\rho_a = \mathrm{Tr}_b\,\rho_{ab}$ is a trace of a $4\times4$ matrix, so the
  edge MI structure of an edge-transitive graph costs a **single**
  contraction.

The two pipelines (plain and symmetry-reduced) are independent and agree to
machine precision — a built-in cross-check of both the code and the
automorphism-covariance proposition behind the reduction. See
[Method](method.md) for details.

## At a glance

```python
import networkx as nx
import spinnet as sn

G = nx.circulant_graph(12, [1, 5])          # wreath graph W(6,2), 4-regular

mi_edges = sn.mi_from_graph(G)              # edge MI, plain scan
mi_sym   = sn.mi_from_graph_symmetric(G)    # same values, orbit-reduced
mi_full  = sn.mi_from_graph(G, full=True)   # all node pairs
```

Continue with [Installation](installation.md) and the
[Quick start](quickstart.md).

## License and citation

spinnet is released under the MIT license. Its dependencies keep their own
licenses. Two of them are GPL-3.0-or-later: pynauty (core) and kahypar (the
optional `kahypar` extra). spinnet's own files stay MIT, but a redistribution
that bundles spinnet with pynauty or kahypar must comply with the GPL. The
README lists the license of every dependency.

Source code: <https://github.com/gczelusta/spinnet>. The software is archived
on Zenodo: [doi:10.5281/zenodo.25384847](https://doi.org/10.5281/zenodo.25384847) covers all versions and resolves
to the latest one; v0.1.0 is [doi:10.5281/zenodo.25384849](https://doi.org/10.5281/zenodo.25384849)
and v0.1.1 is [doi:10.5281/zenodo.25390182](https://doi.org/10.5281/zenodo.25390182). To make results
reproducible, cite the DOI of the version you used, together with the
accompanying papers (in preparation).
