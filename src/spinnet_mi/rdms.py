"""
Reduced density matrices as a reusable data product.

The MI structure needs only entropies, but the very same reduced density
matrices carry everything else about the state's one- and two-node physics:
expectation values <O> = Tr(rho O), correlators, purities, negativities. This
module computes them once, saves them to a compressed `.npz`, and loads them
back, so an expensive contraction never has to be repeated to ask a new
question of the same state.

Index conventions -- these matter as soon as you contract an RDM with an
operator (they are irrelevant for entropies, which are basis-independent):

- each node is ONE QUBIT: the 2-dimensional intertwiner space of a 4-valent
  j=1/2 node, in the orthonormal recoupling basis fixed by `tensors.get_iota()`;
- the four legs of a node are attached in the order the graph's edge list
  visits them (`network.edges_to_pairs`), so relabelling the graph or
  reordering its edges changes this basis by a LOCAL UNITARY. Save the graph
  alongside the matrices (`save_rdms(..., G=G)`) or the basis is ambiguous;
- a pair RDM `rho_ab` is 4x4 over qubit a (x) qubit b with a < b: position 0 is
  the LOWER node label, so the row index is 2*i_a + i_b. Use
  `network.reduce_rho` to trace it back down to one site;
- every matrix returned or stored here is normalised to unit trace.

Typical use:

    rdms = rdm_structure(net, G)              # contract once
    save_rdms("k5.npz", rdms, G=G)
    ...
    rdms, meta = load_rdms("k5.npz")          # later session, no contraction
    mi = mi_from_rdms(rdms)                   # the MI structure, for free
    sz = np.diag([1.0, -1.0])
    m  = expect(rdms[(0,)], sz)               # <sigma_z> on node 0
    c  = expect(rdms[(0, 1)], np.kron(sz, sz))  # <sigma_z sigma_z> on the edge
"""

import json

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .entropy import _rho_fn, entropy_from_rho
from .network import reduce_rho
from .symmetry import _autgrp, pair_orbit_reps


def _canon(e: tuple[int, int]) -> tuple[int, int]:
    a, b = e
    return (a, b) if a <= b else (b, a)


def _unit_trace(rho: np.ndarray) -> np.ndarray:
    '''Normalise an RDM to unit trace (the network path returns <Psi|Psi>).'''
    return rho / np.trace(rho).real


def rdm_structure(net: qtn.TensorNetwork, G: nx.Graph, full: bool = False,
                  symmetric: bool = False, optimize=None, dense_max_n: int = 27,
                  ask_before_contract: bool = False,
                  progbar: bool = False) -> dict[tuple[int, ...], np.ndarray]:
    '''
    All one- and two-node reduced density matrices of the state, keyed by node
    tuple: `(v,)` for a single node (2x2) and `(a, b)` with a < b for a pair
    (4x4). Unit trace. See the module docstring for the index conventions.

    Same contraction strategy and cost as the MI structure functions: only the
    PAIR RDMs are contracted, the single-node ones are traced out of them.

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        G (nx.Graph): graph whose edges (or all of whose node pairs, if `full`)
            are the pairs to compute.
        full (bool): if True, every node pair; else only the edges of G.
        symmetric (bool): if True, contract only ONE pair per orbit of Aut(G).
            The returned dict then holds just those representatives (plus their
            endpoints' single-node RDMs). NOTE: an omitted pair's RDM is
            unitarily equivalent to its representative -- same spectrum, same
            entropy, same purity -- but NOT the same matrix, so a representative
            must not be used for the expectation value of a specific operator
            somewhere else in its orbit. Use `symmetric=False` when you want the
            matrices themselves everywhere.
        optimize (str or cotengra optimizer): contraction path for the large-N
            path (default: get_path_optimizer()).
        dense_max_n (int): contract the dense 2^N state once up to this N.
        ask_before_contract (bool): pause before each contraction.
        progbar (bool): show a progress bar.

    Returns:
        dict[tuple[int, ...], np.ndarray]: node tuple -> reduced density matrix.
    '''
    N = G.number_of_nodes()
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)

    Gp = nx.complete_graph(N) if full else G
    pairs = sorted({_canon(e) for e in Gp.edges()})

    node_orbits = None
    if symmetric:
        generators, node_orbits = _autgrp(G)
        orbit_rep = pair_orbit_reps(pairs, generators)
        pairs = sorted(set(orbit_rep.values()))

    out: dict[tuple[int, ...], np.ndarray] = {}
    for (a, b) in pairs:
        rho_ab = _unit_trace(rho((a, b)))
        out[(a, b)] = rho_ab
        # Single-node RDMs are marginals of the pair -- no extra contraction.
        if (a,) not in out:
            out[(a,)] = reduce_rho(rho_ab, [0], n_sites=2)
        if (b,) not in out:
            out[(b,)] = reduce_rho(rho_ab, [1], n_sites=2)

    # Nodes reached by no computed pair: isolated ones in the plain case, and
    # whole node orbits untouched by a pair representative in the symmetric one.
    if symmetric:
        covered = {node_orbits[k[0]] for k in out if len(k) == 1}
        missing = sorted({node_orbits[v] for v in Gp.nodes()} - covered)
    else:
        missing = [v for v in Gp.nodes() if (v,) not in out]
    for v in missing:
        out[(v,)] = _unit_trace(rho([v]))
    return out


def mi_from_rdms(rdms: dict[tuple[int, ...], np.ndarray],
                 base: float = 2) -> dict[tuple[int, int], float]:
    '''
    Mutual information of every pair present in `rdms`, from the stored matrices
    alone: I(a:b) = S(a) + S(b) - S(ab). No contraction, so this is the cheap
    way back to the MI structure of a saved state.

    Args:
        rdms (dict): as returned by `rdm_structure` / `load_rdms`.
        base (float): logarithm base (default 2, i.e. bits).

    Returns:
        dict[tuple[int, int], float]: pair -> mutual information.

    Raises:
        KeyError: if a pair's endpoint single-node RDM is missing.
    '''
    ent = {k: entropy_from_rho(v, base) for k, v in rdms.items()}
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
    '''
    Expectation value Tr(rho O) in a stored reduced density matrix.

    `op` must be given in the same basis and site order as `rho`: a 2x2 matrix
    for a single-node RDM, a 4x4 one for a pair (e.g. `np.kron(A, B)` for A on
    the lower-labelled node and B on the higher one). See the module docstring.

    Returns:
        float if the imaginary part is numerically zero (as for a Hermitian
        operator), otherwise complex.
    '''
    value = complex(np.trace(rho @ op))
    if abs(value.imag) < 1e-12:
        return float(value.real)
    return value


def _key_to_str(key: tuple[int, ...]) -> str:
    return ",".join(str(i) for i in key)


def _str_to_key(name: str) -> tuple[int, ...]:
    return tuple(int(i) for i in name.split(","))


def save_rdms(path, rdms: dict[tuple[int, ...], np.ndarray],
              G: nx.Graph = None, **meta) -> str:
    '''
    Save reduced density matrices to a compressed `.npz`.

    Pass the graph: the qubit basis is only defined relative to it (see the
    module docstring), and it is stored as a graph6 string so a later session
    can rebuild the exact same state.

    Args:
        path (str or Path): destination; `.npz` is appended if absent.
        rdms (dict): as returned by `rdm_structure`.
        G (nx.Graph): graph the RDMs belong to (nodes labelled 0..N-1).
        **meta (Any): any extra JSON-serialisable metadata to store alongside.

    Returns:
        str: the path actually written.
    '''
    from . import __version__

    payload = {_key_to_str(k): np.asarray(v) for k, v in rdms.items()}
    info = dict(meta)
    if G is not None:
        info["graph6"] = nx.to_graph6_bytes(G, header=False).strip().decode()
        info["n_nodes"] = G.number_of_nodes()
    info.setdefault("normalisation", "unit trace")
    info.setdefault("basis", "intertwiner qubit per node; pair (a,b) ordered a<b")
    info.setdefault("spinnet_mi_version", __version__)
    payload["__meta__"] = np.array(json.dumps(info))

    path = str(path)
    np.savez_compressed(path, **payload)
    return path if path.endswith(".npz") else path + ".npz"


def load_rdms(path) -> tuple[dict[tuple[int, ...], np.ndarray], dict]:
    '''
    Load reduced density matrices written by `save_rdms`.

    Args:
        path (str or Path): the `.npz` file.

    Returns:
        tuple: (rdms, meta) -- the dict keyed by node tuple, and the metadata
        dict (including `graph6`, if the graph was passed to `save_rdms`).
    '''
    with np.load(str(path), allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
        rdms = {_str_to_key(k): z[k] for k in z.files if not k.startswith("__")}
    return rdms, meta
