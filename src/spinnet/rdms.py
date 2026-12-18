r"""
Reduced density matrices as a reusable data product.

The MI structure needs only entropies, but the very same reduced density
matrices carry everything else about the state's one- and two-node physics:
expectation values $\langle O\rangle=\operatorname{Tr}(\rho O)$, correlators,
purities, negativities. This
module computes them once, saves them to a compressed `.npz`, and loads them
back, so an expensive contraction never has to be repeated to ask a new
question of the same state.

Index conventions -- these matter as soon as you contract an RDM with an
operator (they are irrelevant for entropies, which are basis-independent):

- each node is ONE QUBIT: the 2-dimensional intertwiner space of a 4-valent
  $j=\tfrac12$ node, in the orthonormal recoupling basis fixed by
  `tensors.get_iota()`;
- the four legs of a node are attached in the order the graph's edge list
  visits them (`network.edges_to_pairs`), so relabelling the graph or
  reordering its edges changes this basis by a LOCAL UNITARY. Save the graph
  alongside the matrices (`save_rdms(..., G=G)`) or the basis is ambiguous;
- a pair RDM $\rho_{ab}$ is $4\times4$ over qubit $a\otimes$ qubit $b$ with
  $a<b$: position 0 is the LOWER node label, so the row index is $2i_a+i_b$. Use
  `network.reduce_rho` to trace it back down to one site;
- every matrix returned or stored here is normalised to unit trace.

Typical use:

    rdms = rdm_structure(net, G)              # contract once
    save_rdms("k5.npz", rdms, G=G)

    # long run: write a valid file as it goes, and pick it up again after a kill
    rdms = rdm_structure(net, G, full=True, save_path="k5.npz")
    ...
    rdms, meta = load_rdms("k5.npz")          # later session, no contraction
    mi = mi_from_rdms(rdms)                   # the MI structure, for free
    sz = np.diag([1.0, -1.0])
    m  = expect(rdms[(0,)], sz)               # <sigma_z> on node 0
    c  = expect(rdms[(0, 1)], np.kron(sz, sz))  # <sigma_z sigma_z> on the edge
"""

import hashlib
import json
import os

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .entropy import _rho_fn, entropy_from_rho
from .network import HOLONOMY_TAG, _has_holonomies, adjacent_pairs, is_simple, reduce_rho
from .symmetry import _autgrp, _warn_if_holonomies, pair_orbit_reps


def _canon(e: tuple[int, int]) -> tuple[int, int]:
    r'''
    Canonical (sorted) form of a node pair.

    Args:
        e (tuple[int, int]): a node pair in either order.

    Returns:
        tuple[int, int]: `(a, b)` with $a\le b$.
    '''
    a, b = e
    return (a, b) if a <= b else (b, a)


def _unit_trace(rho: np.ndarray) -> np.ndarray:
    r'''
    Normalise an RDM to unit trace (the network path returns
    $\langle\Psi|\Psi\rangle$).

    Args:
        rho (np.ndarray): density matrix with non-zero trace.

    Returns:
        np.ndarray: `rho` divided by the real part of its trace.
    '''
    return rho / np.trace(rho).real


def _graph6(G: nx.Graph) -> str:
    '''
    graph6 string of a simple graph, without header.

    Args:
        G (nx.Graph): simple graph.

    Returns:
        str: the graph6 encoding.
    '''
    return nx.to_graph6_bytes(G, header=False).strip().decode()


def _graph_record(G: nx.Graph) -> dict:
    '''
    How the graph is stored in an RDM file: a graph6 string for a simple graph
    (unchanged format), the full link list in `G.edges()` order for a graph with
    parallel links or self-loops (graph6 cannot represent those). The link order
    also fixes the leg slots, hence the qubit basis.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph, nodes 0..N-1.

    Returns:
        dict: `{"graph6": str}` for a simple graph, otherwise
            `{"multigraph_edges": [[u, v], ...]}` in `G.edges()` order.

    Caveats:
        - A simple graph is identified by graph6 only, which does not encode
          the edge order: two edge orders of one graph compare equal although
          their qubit bases differ by a local unitary.
    '''
    if is_simple(G):
        return {"graph6": _graph6(G)}
    return {"multigraph_edges": [[int(e[0]), int(e[1])] for e in G.edges()]}


class _RDMDict(dict):
    '''
    A plain dict of RDMs that also remembers which state it was computed from,
    so that `save_rdms` can store the state fingerprint without being given
    the network.

    Attributes:
        state_fingerprint (str or None): `_state_fingerprint` of the network
            the RDMs come from (`"flat"` or `"holonomy:<digest>"`); None if
            unknown (e.g. a file saved by an older version).
    '''
    state_fingerprint = None


def _with_fingerprint(rdms: dict, fingerprint) -> _RDMDict:
    '''
    Wrap RDMs in a `_RDMDict` carrying `fingerprint`.

    Args:
        rdms (dict): RDMs keyed by canonical node tuple.
        fingerprint (str or None): state fingerprint to attach.

    Returns:
        _RDMDict: the same entries, with `state_fingerprint` set.
    '''
    out = _RDMDict(rdms)
    out.state_fingerprint = fingerprint
    return out


def _state_fingerprint(net: qtn.TensorNetwork) -> str:
    r'''
    Short identifier of the link states of a network, stored with an RDM
    checkpoint so that a resume on the same graph but a different state is
    rejected.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$.

    Returns:
        str: `"flat"` if no tensor carries `HOLONOMY_TAG`; otherwise `"holonomy:"`
            followed by a SHA-256 digest of the tagged tensors (shapes and data
            rounded to 12 decimals, in the network's tensor order; bond names
            are random in quimb and are not used).

    Caveats:
        - The digest depends on how the network was built: the same holonomy
          state with and without `simplify` gives different fingerprints.
    '''
    if not _has_holonomies(net):
        return "flat"
    h = hashlib.sha256()
    for t in net.tensors:
        if HOLONOMY_TAG not in t.tags:
            continue
        data = np.asarray(t.data, dtype=complex)
        h.update(repr(data.shape).encode())
        # + 0.0 turns -0.0 into 0.0, so equal values hash equally.
        h.update(np.ascontiguousarray(np.round(data.real, 12) + 0.0).tobytes())
        h.update(np.ascontiguousarray(np.round(data.imag, 12) + 0.0).tobytes())
    return "holonomy:" + h.hexdigest()[:16]


def rdm_structure(net: qtn.TensorNetwork, G: nx.Graph, full: bool = False,
                  symmetric: bool = False, optimize=None, dense_max_n: int | str = "auto",
                  ask_before_contract: bool = False, progbar: bool = False,
                  save_path=None, checkpoint_every: int = 10,
                  resume: bool = True, meta: dict = None
                  ) -> dict[tuple[int, ...], np.ndarray]:
    r'''
    All one- and two-node reduced density matrices of the state, keyed by node
    tuple: `(v,)` for a single node ($2\times2$) and `(a, b)` with $a<b$ for a
    pair ($4\times4$, row index $2i_a+i_b$, lower node label first). Unit
    trace. See the module docstring for the index conventions.

    Same contraction strategy and cost as the MI structure functions: only the
    PAIR RDMs are contracted, the single-node ones are traced out of them.

    Pass `save_path` for a long run: the results computed so far are written to
    that `.npz` every `checkpoint_every` pairs (and once more on exit, including
    when the run is interrupted by Ctrl-C or an error), each write being atomic
    (temporary file + `os.replace`), so the file on disk is always a complete,
    loadable set of RDMs -- just of a subset of the pairs. Re-running with the
    same `save_path` loads it and computes only what is missing.

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see
            `network.partial_trace`).
        G (nx.Graph or nx.MultiGraph): graph whose adjacent node pairs (or
            all of whose node pairs, if `full`) are the pairs to compute
            (`network.adjacent_pairs`: distinct nodes, each pair once).
        full (bool): if True, every node pair; else only the edges of `G`.
        symmetric (bool): if True, contract only ONE pair per orbit of
            $\mathrm{Aut}(G)$.
            Valid for the flat state; warns for a network with holonomies.
            The returned dict then holds just those representatives (plus their
            endpoints' single-node RDMs). NOTE: an omitted pair's RDM is
            unitarily equivalent to its representative -- same spectrum, same
            entropy, same purity -- but NOT the same matrix, so a representative
            must not be used for the expectation value of a specific operator
            somewhere else in its orbit. Use `symmetric=False` when you want
            the matrices themselves everywhere; `orbit_map` says which
            representative stands for which node/pair, and
            `mi_from_rdms(..., G=G)` expands the reduced set to the MI of every
            edge. Pair representatives are canonical (the lexicographically
            smallest pair of each orbit); the stored single-node RDMs are the
            endpoints of those pairs (plus the smallest node of any orbit no
            representative touches). So an edge-transitive graph (vertex-
            transitive or not) gives exactly one pair, its smallest edge (`(0, 1)` if nodes 0 and
            1 are adjacent), and its two endpoints.
        optimize (str or cotengra optimizer): contraction path for the large-N
            path (default: `get_path_optimizer()`).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): pause before each contraction.
        progbar (bool): show a progress bar.
        save_path (str or Path): checkpoint file. Written incrementally; also
            read back first when `resume`.
        checkpoint_every (int): write the file after this many newly computed
            pairs (default 10; $\le 0$ disables intermediate writes, leaving only
            the one on exit).
        resume (bool): if True (default) and `save_path` exists, load it and
            skip the pairs it already holds. The RDMs found there are kept in
            the result even if the current call would not have computed them,
            so a checkpoint is never truncated by a narrower re-run.
        meta (dict): extra metadata to store in the file (see `save_rdms`).
            The key `state_fingerprint` is set here (see Caveats).

    Returns:
        dict[tuple[int, ...], np.ndarray]: canonical sorted node tuple ->
            unit-trace reduced density matrix (`(v,)`: $2\times2$, `(a, b)`
            with $a<b$: $4\times4$).
            A dict subclass whose attribute `state_fingerprint` (`"flat"` or
            `"holonomy:<digest>"`) is stored by `save_rdms`.

    Raises:
        ValueError: if `save_path` holds RDMs of a different graph, or of a
            different state on the same graph (other holonomies, or flat vs
            holonomies).

    Caveats:
        - `symmetric=True` returns orbit representatives only: spectra are
          right, but they are NOT valid for operator expectations elsewhere
          in the orbit (use `orbit_map` / `mi_from_rdms(..., G=G)`).
        - `symmetric=True` is wrong in general with holonomies (it warns).
        - Resuming compares the graph and a fingerprint of the holonomies
          (`state_fingerprint`: `"flat"` or a digest of the holonomy link
          tensors). The digest depends on how the network was built, so the
          same holonomy state with a different `simplify` is rejected too.
          Files without a graph or fingerprint (saved directly with
          `save_rdms`, or by an older version) skip those checks.
        - The matrices are in a basis fixed by the edge order of `G`; keep `G`
          (or save it with the file) to interpret them.
    '''
    N = G.number_of_nodes()
    pairs = sorted({_canon(e) for e in adjacent_pairs(G, full=full)})

    node_orbits = None
    if symmetric:
        _warn_if_holonomies(net)
        generators, node_orbits = _autgrp(G)
        orbit_rep = pair_orbit_reps(pairs, generators)
        pairs = sorted(set(orbit_rep.values()))

    meta = {**(meta or {}), "state_fingerprint": _state_fingerprint(net)}
    out: dict[tuple[int, ...], np.ndarray] = {}
    if save_path is not None and resume and os.path.exists(_npz_path(save_path)):
        out, old_meta = load_rdms(_npz_path(save_path))
        new = _graph_record(G)
        old = {k: old_meta[k] for k in ("graph6", "multigraph_edges") if k in old_meta}
        if old and old != new:
            raise ValueError(
                f"{_npz_path(save_path)} holds RDMs of a different graph "
                f"({old!r} != {new!r}); the qubit basis is defined relative to "
                "the graph, so they cannot be mixed. "
                "Use another path or resume=False.")
        old_fp = old_meta.get("state_fingerprint")
        if old_fp is not None and old_fp != meta["state_fingerprint"]:
            raise ValueError(
                f"{_npz_path(save_path)} holds RDMs of a different state on this "
                f"graph (state fingerprint {old_fp!r} != "
                f"{meta['state_fingerprint']!r}: other holonomies, or a network "
                "built differently). Use another path or resume=False.")
        pairs = [pair for pair in pairs if pair not in out]

    # Contract the state only if there is anything left to do (this is the
    # expensive step below dense_max_n, and a finished checkpoint skips it).
    rho = None

    def get_rho(nodes):
        nonlocal rho
        if rho is None:
            rho = _rho_fn(net, N, dense_max_n, optimize,
                          ask_before_contract=ask_before_contract,
                          progbar=progbar, subsets=pairs)
        return rho(nodes)

    n_new = 0
    completed = False
    try:
        for (a, b) in pairs:
            rho_ab = _unit_trace(get_rho((a, b)))
            out[(a, b)] = rho_ab
            # Single-node RDMs are marginals of the pair -- no extra contraction.
            if (a,) not in out:
                out[(a,)] = reduce_rho(rho_ab, [0], n_sites=2)
            if (b,) not in out:
                out[(b,)] = reduce_rho(rho_ab, [1], n_sites=2)
            n_new += 1
            if (save_path is not None and checkpoint_every > 0
                    and n_new % checkpoint_every == 0):
                save_rdms(save_path, out, G=G, complete=False, **meta)

        # Nodes reached by no computed pair: isolated ones in the plain case,
        # and whole node orbits untouched by a pair representative in the
        # symmetric one.
        if symmetric:
            covered = {node_orbits[k[0]] for k in out if len(k) == 1}
            missing = sorted({node_orbits[v] for v in range(N)} - covered)
        else:
            missing = [v for v in range(N) if (v,) not in out]
        for v in missing:
            out[(v,)] = _unit_trace(get_rho([v]))
        completed = True
    finally:
        # Also runs on KeyboardInterrupt / error: whatever was contracted is
        # saved, and the file stays a valid (partial) set of RDMs.
        if save_path is not None:
            save_rdms(save_path, out, G=G, complete=completed, **meta)
    return _with_fingerprint(out, meta["state_fingerprint"])


def orbit_map(G: nx.Graph, rdms: dict[tuple[int, ...], np.ndarray],
              full: bool = False) -> dict[tuple[int, ...], tuple[int, ...]]:
    r'''
    Which stored RDM represents which node / pair.

    `rdm_structure(..., symmetric=True)` stores one RDM per orbit of $\mathrm{Aut}(G)$;
    this maps EVERY node key `(v,)` and pair key `(a, b)` to the key actually
    present in `rdms` that is unitarily equivalent to it (itself, whenever it is
    present). Use it to read a spectral quantity -- entropy, MI, purity,
    eigenvalues -- off a representative:

        om = orbit_map(G, rdms)
        S_v = entropy_from_rho(rdms[om[(v,)]])      # any node v

    It does NOT make a representative usable for the expectation value of an
    operator on another member of the orbit: the two matrices differ by the
    local unitary implementing the automorphism (see the module docstring).

    Keys whose orbit has no representative in `rdms` are omitted, so this also
    works on a partial checkpoint.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph the RDMs belong to, nodes
            0..N-1.
        rdms (dict): as returned by `rdm_structure` / `load_rdms`.
        full (bool): map all node pairs, not just the edges of `G`.

    Returns:
        dict[tuple[int, ...], tuple[int, ...]]: canonical key (`(v,)` or
            `(a, b)` with $a<b$) -> key present in `rdms`.

    Caveats:
        - Only valid for the flat state: with holonomies, orbit members are
          not unitarily equivalent in general.
        - Spectral quantities only: never use the mapped RDM for an operator
          expectation on another orbit member.
    '''
    N = G.number_of_nodes()
    generators, node_orbits = _autgrp(G)

    members: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    pairs = sorted({_canon(e) for e in adjacent_pairs(G, full=full)})
    for pair, rep in pair_orbit_reps(pairs, generators).items():
        members.setdefault(rep, []).append(pair)
    for v in range(N):
        members.setdefault((node_orbits[v],), []).append((v,))

    out: dict[tuple[int, ...], tuple[int, ...]] = {}
    for group in members.values():
        stored = next((k for k in group if k in rdms), None)
        if stored is None:
            continue                      # nothing of this orbit was computed
        for key in group:
            out[key] = key if key in rdms else stored
    return out


def mi_from_rdms(rdms: dict[tuple[int, ...], np.ndarray], base: float = 2,
                 G: nx.Graph = None, full: bool = False
                 ) -> dict[tuple[int, int], float]:
    r'''
    Mutual information of every pair present in `rdms`, from the stored matrices
    alone: $I(a{:}b)=S(a)+S(b)-S(ab)$. No contraction, so this is the cheap
    way back to the MI structure of a saved state.

    Pass `G` to expand a symmetry-reduced set (`rdm_structure(symmetric=True)`,
    which stores one RDM per orbit) to the MI of EVERY edge -- or of every node
    pair with `full=True`. That is exact: entropies, unlike the matrices
    themselves, are constant on orbits of $\mathrm{Aut}(G)$ (see `orbit_map`).

    Args:
        rdms (dict): as returned by `rdm_structure` / `load_rdms`.
        base (float): logarithm base (default 2, i.e. bits).
        G (nx.Graph or nx.MultiGraph): graph the RDMs belong to; given, the
            result covers all of its edges (or all node pairs if `full`) by
            orbit-broadcasting. Default None: only the pairs in `rdms`.
        full (bool): with `G`, cover all node pairs instead of the edges.

    Returns:
        dict[tuple[int, int], float]: canonical pair `(a, b)`, $a<b$ -> mutual
            information. With `G`, pairs whose orbit is absent from `rdms` (a
            partial checkpoint) are omitted.

    Raises:
        KeyError: without `G`, if a pair's endpoint single-node RDM is missing.

    Caveats:
        - Keys are sorted tuples, not oriented as `G.edges()` yields them
          (unlike `entropy.mutual_information_structure`).
        - Orbit-broadcasting with `G` is exact only for the flat state.
    '''
    ent = {k: entropy_from_rho(v, base) for k, v in rdms.items()}

    if G is not None:
        om = orbit_map(G, rdms, full=full)
        mi = {}
        for e in adjacent_pairs(G, full=full):
            a, b = key = _canon(e)
            if key not in om:
                continue                  # orbit not computed (partial file)
            mi[key] = ent[om[(a,)]] + ent[om[(b,)]] - ent[om[key]]
        return mi

    mi = {}
    for key in rdms:
        if len(key) != 2:
            continue
        a, b = key
        for v in (a, b):
            if (v,) not in ent:
                raise KeyError(f"single-node RDM {(v,)} missing, needed for pair {key}")
        mi[key] = ent[(a,)] + ent[(b,)] - ent[key]
    return mi


def expect(rho: np.ndarray, op: np.ndarray) -> complex | float:
    r'''
    Expectation value $\operatorname{Tr}(\rho O)$ in a stored reduced density
    matrix.

    `op` must be given in the same basis and site order as `rho`: a $2\times2$
    matrix for a single-node RDM, a $4\times4$ one for a pair (e.g.
    `np.kron(A, B)` for $A$ on the lower-labelled node and $B$ on the higher
    one). See the module docstring.

    Args:
        rho (np.ndarray): stored RDM ($2\times2$ or $4\times4$, unit trace).
        op (np.ndarray): operator of the same shape, same basis and site order.

    Returns:
        float if the imaginary part is numerically zero (absolute tolerance
            $10^{-12}$, as for a Hermitian operator), otherwise complex.

    Caveats:
        - The qubit basis depends on the edge order of `G` (local unitary), so
          `op` must be expressed in that basis.
        - Invalid on a symmetric-run representative standing in for another
          node or pair of its orbit (see `orbit_map`).
    '''
    value = complex(np.trace(rho @ op))
    if abs(value.imag) < 1e-12:
        return float(value.real)
    return value


def _key_to_str(key: tuple[int, ...]) -> str:
    '''
    Encode an RDM key as an `.npz` entry name.

    Args:
        key (tuple[int, ...]): node tuple, e.g. (0, 3).

    Returns:
        str: comma-separated labels, e.g. "0,3".
    '''
    return ",".join(str(i) for i in key)


def _str_to_key(name: str) -> tuple[int, ...]:
    '''
    Decode an `.npz` entry name back to an RDM key.

    Args:
        name (str): comma-separated node labels, e.g. "0,3".

    Returns:
        tuple[int, ...]: the node tuple, e.g. (0, 3).
    '''
    return tuple(int(i) for i in name.split(","))


def _npz_path(path) -> str:
    '''
    Normalise a file path to end in `.npz`.

    Args:
        path (str or Path): file path.

    Returns:
        str: the path, with `.npz` appended if absent (as numpy's savez does).
    '''
    path = os.fspath(path)
    return path if path.endswith(".npz") else path + ".npz"


def save_rdms(path, rdms: dict[tuple[int, ...], np.ndarray],
              G: nx.Graph = None, net: qtn.TensorNetwork = None, **meta) -> str:
    '''
    Save reduced density matrices to a compressed `.npz`.

    The write is atomic -- a temporary file next to the target, then
    `os.replace` -- so an interrupted save can never leave a truncated or
    unreadable file in place of a good one. `rdm_structure(save_path=...)` uses
    this to checkpoint a long run.

    Pass the graph: the qubit basis is only defined relative to it (see the
    module docstring). A simple graph is stored as a graph6 string (meta key
    `graph6`); a graph with parallel links or self-loops as its link list in
    `G.edges()` order (meta key `multigraph_edges`), so a later session can
    rebuild the exact same state.

    Args:
        path (str or Path): destination; `.npz` is appended if absent.
        rdms (dict): as returned by `rdm_structure`.
        G (nx.Graph): graph the RDMs belong to (nodes labelled 0..N-1).
        net (qtn.TensorNetwork): network the RDMs were computed from; its
            state fingerprint (`"flat"` or a digest of the holonomies) is stored
            as `state_fingerprint`. Default None: the fingerprint carried by
            `rdms` (set by `rdm_structure` and `load_rdms`) is used, if any.
        **meta (Any): any extra JSON-serialisable metadata to store alongside.
            `rdm_structure` sets `complete` (False in an intermediate
            checkpoint), and `n_pairs` / `n_nodes_rdm` are added here.

    Writes one array per RDM, named by its node tuple ("0" or "0,3"), and a
    JSON string `__meta__` with `meta`, the graph record and `n_nodes` (if `G`
    is given), `state_fingerprint` (if known, see `net`), `n_pairs`,
    `n_nodes_rdm`, and the defaults `normalisation`, `basis` and
    `spinnet_version` (kept if already in `meta`).

    Returns:
        str: the path actually written.

    Caveats:
        - Without `G` the basis is ambiguous, and a later
          `rdm_structure(save_path=...)` cannot reject a different graph.
        - A plain dict (not from `rdm_structure` / `load_rdms`) saved without
          `net` has no fingerprint, so a resume cannot reject another state.
        - The graph record and `n_pairs` / `n_nodes_rdm` override the same
          keys in `meta`.
    '''
    from . import __version__

    payload = {_key_to_str(k): np.asarray(v) for k, v in rdms.items()}
    info = dict(meta)
    if net is not None:
        info["state_fingerprint"] = _state_fingerprint(net)
    elif getattr(rdms, "state_fingerprint", None) is not None:
        info.setdefault("state_fingerprint", rdms.state_fingerprint)
    if G is not None:
        info.update(_graph_record(G))
        info["n_nodes"] = G.number_of_nodes()
    info["n_pairs"] = sum(1 for k in rdms if len(k) == 2)
    info["n_nodes_rdm"] = sum(1 for k in rdms if len(k) == 1)
    info.setdefault("normalisation", "unit trace")
    info.setdefault("basis", "intertwiner qubit per node; pair (a,b) ordered a<b")
    info.setdefault("spinnet_version", __version__)
    payload["__meta__"] = np.array(json.dumps(info))

    path = _npz_path(path)
    tmp = f"{path}.part{os.getpid()}"
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)   # atomic: the old file survives until this point
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def load_rdms(path) -> tuple[dict[tuple[int, ...], np.ndarray], dict]:
    '''
    Load reduced density matrices written by `save_rdms`.

    A file left behind by an interrupted `rdm_structure(save_path=...)` run
    loads exactly like a finished one -- it simply holds fewer pairs, and its
    metadata says `complete: False`.

    Args:
        path (str or Path): the `.npz` file (the extension may be omitted).

    Returns:
        tuple: (rdms, meta) -- the dict keyed by canonical node tuple (unit
            trace, as saved; its `state_fingerprint` attribute is taken from
            the metadata, so saving it again keeps it), and the metadata dict
            (including `graph6`, or `multigraph_edges` for a multigraph, if
            the graph was passed to `save_rdms`, and `state_fingerprint` if
            known; empty if the file has no metadata).

    Caveats:
        - Check `meta.get("complete")` (set by `rdm_structure`): a checkpoint
          of an interrupted run holds only some of the pairs.
    '''
    path = os.fspath(path)
    if not os.path.exists(path):
        path = _npz_path(path)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
        rdms = {_str_to_key(k): z[k] for k in z.files if not k.startswith("__")}
    return _with_fingerprint(rdms, meta.get("state_fingerprint")), meta
