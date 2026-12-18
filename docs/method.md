# Method

How the library computes exact entropies and MI without ever building the
$2^N$ state (unless that is the cheap option), and how marginalisation plus
graph symmetry turn $O(N + E)$ contractions into $O(\#\text{pair orbits})$.

## Reduced density matrices from the doubled network

The state $|\Psi_\Gamma\rangle$ is a tensor network: one 4-valent
$j=1/2$ intertwiner per node (open qubit index $k_i$) and one $2\times2$
matrix per link — the singlet for the flat state, `singlet @ h.T` for a link
with holonomy $h$ (`holonomy_network`). For a subset $A$ of nodes, the reduced density matrix

$$
\rho_A = \mathrm{Tr}_{\bar A}\,|\Psi\rangle\langle\Psi|
$$

is contracted **directly** from the doubled ket–bra network: the bra is the
conjugated copy with all *inner* bonds renamed (so the two copies do not
contract internally), traced nodes *share* their physical index between ket
and bra (which sums them out), and kept nodes get distinct open row/column
indices. See `spinnet.network.partial_trace`.

The contraction cost is governed by the induced width of the contraction
order — essentially the **treewidth** of the doubled graph — not by $2^N$.
Low-treewidth families (rings, wreath graphs $W(n,2)$, tori $T_{n,n}$) stay
polynomial and reach high $N$; generic 4-regular expanders remain
exponential (tensor-network contraction is #P-hard in general — this is
fundamental, not an implementation limit).

Entropies then come from `eigvalsh` of the (Hermitian, PSD) RDM, with
self-normalisation by $\mathrm{Tr}\rho$, so the input network need not be
normalised.

## The hybrid strategy

Computing a full MI structure needs up to $\binom{N}{2}$ pair RDMs (only $E$ of
them when just the edge MI is wanted). Two strategies
(`spinnet.entropy._rho_fn`):

- **dense-once:** contract $|\Psi\rangle$ a single time into a dense tensor
  (`contract_state`), copy it into node order, and trace every RDM from it
  (one `tensordot` per RDM over the traced blocks). It costs $2^N$ memory and
  $O(2^N)$ time per RDM, independent of the graph.
- **per-RDM network path:** contract each RDM from the doubled network with a
  `'greedy'` path (by default) or a hyper-optimized `cotengra` algorithm. The
  cost is set by the contraction width, which varies strongly between graphs
  of the same $N$.

The default `dense_max_n="auto"` chooses per call:

- $N \le 20$: dense (both are sub-second; estimating would cost more).
- $N > 27$: network (the dense state would need more than 1 GiB).
- In between, the faster by estimate. Network: the summed greedy
  contraction cost of the RDMs that will be requested, plus a fixed overhead
  per RDM. Dense: the cost of contracting the state plus one $2^N$ trace per
  RDM. The constants were fitted to the benchmark
  (`benchmarks/calibrate_auto.py`). The greedy paths found for the estimate
  are reused by the network contractions, so the estimate costs nothing extra
  when the network path wins. The dense estimate is computed first, and the
  network sum stops as soon as it reaches it (the terms are non-negative, so
  the decision is that of the full sum); when dense wins, this typically
  takes a fifth of the paths. Extrapolating from a small sample of pairs
  would be unreliable, because the pair costs are heavy-tailed. With few RDMs, e.g. one per orbit, the network
  path is favoured, because dense still pays for the whole state.

An integer `dense_max_n` restores the plain rule: dense exactly when
$N \le$ `dense_max_n` (`0` forces the network path).

!!! note "Why greedy, not a hyper-optimizer"
    Each RDM has a *different* open-index set, so a cached hyper-optimized
    path never hits, and a single hyperopt **search** costs seconds —
    thousands of times more than the tiny contraction it optimises. For one genuinely
    large, high-treewidth contraction you can still pass an explicit
    `cotengra` optimizer via `optimize=`.

## Only the pair RDMs are contracted

$I(a\!:\!b) = S(a) + S(b) - S(ab)$ needs the two single-node states as well —
but they are *marginals* of the pair state,

$$
\rho_a = \mathrm{Tr}_b\,\rho_{ab},
$$

a trace over one qubit of a $4\times4$ matrix (`spinnet.network.reduce_rho`),
which costs nothing next to a contraction. So the structure functions contract
**pair RDMs only** and read every single-node entropy off the first pair that
contains that node; the $N$ separate single-node contractions of the naive
scheme disappear. This is exact — the same matrix the direct contraction would
return, to machine precision.

The saving is largest exactly where contractions are expensive. On the
per-RDM network path, a plain scan of the edges needs $E$ contractions instead
of $N + E$ (for a 4-regular graph, $E = 2N$: $2N$ instead of $3N$).

Together with the orbit reduction below, the effect is strongest on an
edge-transitive graph. All its edges form one orbit, so the pair entropies
need a single contraction. Contracting single-node RDMs separately would add
one contraction per node orbit, and an edge-transitive graph has at most two:
every node is an end of some edge, and every edge is the image of one edge
$(a, b)$, so every node lies in the orbit of $a$ or of $b$. That is one more
contraction on a vertex-transitive graph and two more on a graph that is not
(the two halves of a bipartite graph such as the Folkman graph). Reading the
single-node entropies off the pair RDM removes these, so the whole edge MI
structure costs **one** contraction.

## Symmetry reduction

If $\sigma \in \mathrm{Aut}(\Gamma)$, the permutation of nodes acts on the
**flat** state by **local unitaries** (automorphism covariance):
$P_\sigma|\Psi\rangle = \big(\bigotimes_v u_v\big)|\Psi\rangle$. Hence
$\rho_{\sigma(A)}$ is unitarily equivalent to $\rho_A$, and every entropy is
constant on orbits of $\mathrm{Aut}(\Gamma)$.

!!! note "Proof"
    The statement and its proof are given in the paper describing spinnet
    (Proposition "Automorphism covariance", Section "Symmetry reduction"):
    G. Czelusta, *Spinnet: exact quantum-information and quantum-geometry
    structure of spin-network states via tensor networks and graph symmetry*,
    in preparation.

The `*_symmetric` functions exploit this exactly:

1. get generators and node orbits of $\mathrm{Aut}(\Gamma)$ from `nauty`
   (via `pynauty`);
2. partition node pairs into orbits with a union-find closure over the
   generators (`pair_orbit_reps`);
3. contract **one representative pair RDM per pair-orbit** and broadcast the
   entropy to the whole orbit;
4. trace each of those RDMs down to its two endpoints and broadcast the
   single-node entropies over their node orbits. Every node orbit is reached
   this way: each node lies on some edge, and automorphisms map edges to edges,
   so an endpoint of some pair-orbit representative lies in its orbit.

This is $O(\#\text{pair orbits})$ contractions — for the edge structure one per
edge orbit, so a single contraction on any edge-transitive graph, whether or
not it is vertex-transitive (e.g. the Folkman graph, with two node orbits) —
and degrades gracefully to the plain scan when
$\mathrm{Aut}(\Gamma)$ is trivial. The reduction is *exact*: it returns
identical values to the plain scan, not approximations.

With holonomies, $\sigma$ maps the state to the one with permuted holonomies
(inverted on links whose orientation it reverses), so the covariance holds only
for holonomy assignments invariant under $\mathrm{Aut}(\Gamma)$ up to gauge —
not in general, not even for the same holonomy on every link. The `*_symmetric`
functions use the automorphisms of the bare graph and therefore warn when given
a network with holonomies; use the plain functions for such states.

## Cross-validation

The plain and orbit-reduced pipelines share almost no code path: one loops
over all nodes/pairs, the other trusts the group theory. Their agreement to
machine precision is simultaneously

- a regression test of the contraction machinery, and
- a numerical verification of the automorphism-covariance proposition that
  underlies the reduction (and the paper's uniform-MI theorem).

The test suite (`tests/test_mi.py`) additionally forces the network path
(`dense_max_n=0`) and checks it against the dense path, and pins the known
value $I(K_5) = 0.122613$ bits on all 10 edges.
