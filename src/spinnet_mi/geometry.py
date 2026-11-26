"""
Geometry of the quantum tetrahedra: dihedral angles, volume and their
correlations between nodes.

A 4-valent node whose links carry spin j is a quantum tetrahedron: the four
face normals are the SU(2) generators J_1..J_4 of its legs (face areas
proportional to sqrt(j(j+1))), closed by J_1 + J_2 + J_3 + J_4 = 0 on the
intertwiner space. Geometric operators are SU(2)-invariant functions of the
J_a, so they act on the intertwiner (the node's qubit for j = 1/2):

- dihedral angle between faces a and b (interior angle):
      cos(theta_ab) = - J_a . J_b / (j (j + 1)).
  The regular tetrahedron has cos(theta) = 1/3; on the maximally mixed
  intertwiner state the mean is 1/3 for every pair. By closure,
  J_a . J_b = J_c . J_d for complementary pairs: three independent operators,
  summing to a multiple of the identity -- their traceless parts span the
  SHAPE plane (for j = 1/2 a plane of qubit observables).
- oriented volume Q = J_a . (J_b x J_c) (sign = orientation, "chirality"),
  volume V = (sqrt(2)/3) sqrt(|Q|), in units of (8 pi gamma l_P^2)^(3/2).
  For j = 1/2, |Q| is a multiple of the identity (Q has eigenvalues +-q), so
  V is sharp and its correlations vanish identically: the nontrivial
  "volume" correlation of j = 1/2 nodes is that of Q.

Leg slots. Operators are defined per leg slot of a node (0..3). For the flat
state of `network.flat_network` slots are assigned by `network.edges_to_pairs`
in edge-list order; `link_slots(G)` returns that assignment so that a dihedral
angle can be asked for "between links e and f at node v".

Invariants. Relabelling the legs of a node acts on its qubit by the 2-dim
irrep of S_3: an orthogonal map of the shape plane and a sign on the Q axis.
Hence, for the connected correlation matrix of two nodes in the frame
(E_0, E_1: shape plane, E_2: Q axis; `geometric_frame`), the singular values of
the shape-shape block, |T_22| (orientation correlation) and the norm of the
mixed blocks do not depend on the edge order and are constant on Aut(G) pair
orbits; `geometric_structure` returns these and allows `symmetric=True`.
Slot-specific quantities (a given dihedral angle, the signed Q correlation)
depend on the slot assignment and are computed on the plain path only.
"""

import itertools
from functools import lru_cache

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .entanglement import pair_structure
from .entropy import _rho_fn
from .network import adjacent_pairs, flat_network, reduce_rho
from .tensors import get_iota

_QUANTITIES = ("shape", "volume", "all")


# --------------------------------------------------------------------------
# operators
# --------------------------------------------------------------------------
def spin_matrices(two_j: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''Spin-j generators (Jx, Jy, Jz), dimension 2j+1, basis m = j, j-1, ..., -j.'''
    j = two_j / 2
    m = j - np.arange(two_j + 1)
    jp = np.zeros((two_j + 1, two_j + 1))
    for i in range(1, two_j + 1):               # <m+1| J+ |m>
        jp[i - 1, i] = np.sqrt(j * (j + 1) - m[i] * (m[i] + 1))
    jx = (jp + jp.T) / 2
    jy = (jp - jp.T) / 2j
    jz = np.diag(m)
    return jx, jy.astype(complex), jz


def _leg_op(slot: int, op: np.ndarray, d: int) -> np.ndarray:
    mats = [np.eye(d)] * 4
    mats[slot] = op
    out = mats[0]
    for x in mats[1:]:
        out = np.kron(out, x)
    return out


def _intertwiner(iota, two_j):
    iota = get_iota() if iota is None else np.asarray(iota)
    d = two_j + 1
    if iota.shape[1:] != (d, d, d, d):
        raise ValueError(f"iota has leg dimensions {iota.shape[1:]}, expected ({d},)*4 for "
                         f"two_j = {two_j}")
    return iota.reshape(iota.shape[0], d ** 4), d


def _project(op: np.ndarray, iota, two_j) -> np.ndarray:
    '''Restrict an operator on the four legs to the intertwiner space.'''
    m, _ = _intertwiner(iota, two_j)
    return m.conj() @ op @ m.T


def _check_slots(*slots):
    for s in slots:
        if s not in (0, 1, 2, 3):
            raise ValueError(f"leg slots are 0..3, got {s}")
    if len(set(slots)) != len(slots):
        raise ValueError(f"leg slots must be distinct, got {slots}")


@lru_cache(maxsize=None)
def _dot_default(a: int, b: int) -> np.ndarray:
    return dot_operator(a, b, iota=get_iota(), two_j=1)


def dot_operator(a: int, b: int, iota: np.ndarray = None, two_j: int = 1) -> np.ndarray:
    '''
    J_a . J_b on the intertwiner space (Hermitian, dimension = number of
    intertwiners; 2x2 for j = 1/2).

    Args:
        a (int): leg slot (0..3).
        b (int): another leg slot.
        iota (np.ndarray): intertwiner tensor, shape (n_k, d, d, d, d) with
            orthonormal k-components (default: tensors.get_iota(), j = 1/2;
            for other spins e.g. engine.Wigner4j(j, j, j, j).tensor_numeric()).
        two_j (int): twice the spin of the four legs (d = two_j + 1).
    '''
    _check_slots(a, b)
    _, d = _intertwiner(iota, two_j)
    J = spin_matrices(two_j)
    return _project(sum(_leg_op(a, s, d) @ _leg_op(b, s, d) for s in J), iota, two_j)


def cos_dihedral_operator(a: int, b: int, iota: np.ndarray = None, two_j: int = 1) -> np.ndarray:
    '''
    Cosine of the (interior) dihedral angle between faces a and b,
    cos(theta_ab) = -J_a . J_b / (j (j + 1)); 1/3 for a regular tetrahedron.
    '''
    j = two_j / 2
    op = _dot_default(*sorted((a, b))) if iota is None and two_j == 1 \
        else dot_operator(a, b, iota, two_j)
    return -op / (j * (j + 1))


def oriented_volume_operator(slots: tuple[int, int, int] = (0, 1, 2), iota: np.ndarray = None,
                             two_j: int = 1) -> np.ndarray:
    '''
    Oriented volume Q = J_a . (J_b x J_c) for slots (a, b, c) (Hermitian,
    traceless; eigenvalues +-sqrt(3)/4 for j = 1/2). Any three slots give +-Q:
    permuting (a, b, c) multiplies Q by the sign of the permutation, and by
    closure replacing a slot by the fourth one only changes the sign
    (e.g. Q(1, 2, 3) = -Q(0, 1, 2)).
    '''
    a, b, c = slots
    _check_slots(a, b, c)
    _, d = _intertwiner(iota, two_j)
    J = spin_matrices(two_j)
    op = 0
    for i, k, l in itertools.permutations(range(3)):
        sign = np.linalg.det(np.eye(3)[[i, k, l]])
        op = op + sign * _leg_op(a, J[i], d) @ _leg_op(b, J[k], d) @ _leg_op(c, J[l], d)
    return _project(op, iota, two_j)


def volume_operator(iota: np.ndarray = None, two_j: int = 1) -> np.ndarray:
    '''
    Volume V = (sqrt(2)/3) sqrt(|Q|) of the quantum tetrahedron (units of
    (8 pi gamma l_P^2)^(3/2)). For j = 1/2 it is a multiple of the identity.
    '''
    w, U = np.linalg.eigh(oriented_volume_operator((0, 1, 2), iota, two_j))
    return (U * (np.sqrt(2) / 3 * np.sqrt(np.abs(w)))) @ U.conj().T


@lru_cache(maxsize=1)
def _frame_default():
    return _frame(get_iota(), 1)


def _frame(iota, two_j):
    o = dot_operator(0, 1, iota, two_j)
    if o.shape != (2, 2):
        raise ValueError("the geometric frame is defined for qubit nodes (j = 1/2) only")
    e0 = o - np.trace(o) / 2 * np.eye(2)
    e0 = e0 / np.sqrt(np.real(np.trace(e0 @ e0)) / 2)
    q = oriented_volume_operator((0, 1, 2), iota, two_j)
    e2 = q / np.sqrt(np.real(np.trace(q @ q)) / 2)
    e1 = (e2 @ e0 - e0 @ e2) / 2j
    return np.array([e0, e1, e2])


def geometric_frame(iota: np.ndarray = None, two_j: int = 1) -> np.ndarray:
    '''
    Orthonormal frame of traceless qubit observables, E[0], E[1], E[2] with
    E_i^2 = 1 and Tr(E_i E_j)/2 = delta_ij: E[0], E[1] span the shape
    (dihedral-angle) plane, E[2] is the oriented-volume axis. j = 1/2 only.
    '''
    return _frame_default() if iota is None and two_j == 1 else _frame(iota, two_j)


# --------------------------------------------------------------------------
# link bookkeeping
# --------------------------------------------------------------------------
def link_slots(G: nx.Graph, pairs: list[tuple[int, int]] = None) -> dict[int, list]:
    '''
    Which link occupies which leg slot of every node.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph of the network.
        pairs (list[tuple[int, int]]): leg-index pairs (4*node + slot) of the
            links in G.edges() order, if the network was wired differently
            (e.g. spec["pairs"] of circuits.build_circuit). Default: the
            wiring of network.flat_network, i.e. network.edges_to_pairs.
    Returns:
        dict[int, list]: node -> list of 4 entries, slot s -> the link at
        that slot, as yielded by G.edges() ((u, v), or (u, v, key) for a
        MultiGraph). A self-loop appears in two slots.
    '''
    from .network import edges_to_pairs

    links = list(G.edges(keys=True)) if G.is_multigraph() else list(G.edges())
    if pairs is None:
        pairs = edges_to_pairs(G.edges(), N=G.number_of_nodes())
    out = {v: [None] * 4 for v in range(G.number_of_nodes())}
    for link, (p, q) in zip(links, pairs):
        for leg in (p, q):
            out[leg // 4][leg % 4] = link
    return out


def _slot_of(slots_v: list, v: int, link) -> list[int]:
    found = [s for s, e in enumerate(slots_v) if e is not None and
             (tuple(e) == tuple(link) or (len(link) == 2 and tuple(e[:2]) in (tuple(link), tuple(link)[::-1])))]
    if not found:
        raise ValueError(f"link {link} is not at node {v}")
    return found


# --------------------------------------------------------------------------
# from density matrices
# --------------------------------------------------------------------------
def node_geometry(rho_v: np.ndarray) -> dict:
    '''
    Mean geometry of one j = 1/2 tetrahedron from its 2x2 reduced density
    matrix (normalised here): <cos theta_ab> for the six slot pairs, <Q>, its
    spread Delta Q, <V>, and the length of the shape Bloch vector (0: the
    dihedral angles are those of the regular tetrahedron on average).
    '''
    rho_v = np.asarray(rho_v) / np.trace(rho_v).real
    ev = lambda op: float(np.real(np.trace(rho_v @ op)))
    q = oriented_volume_operator()
    frame = geometric_frame()
    return {"cos_dihedral": {(a, b): ev(cos_dihedral_operator(a, b))
                             for a, b in itertools.combinations(range(4), 2)},
            "Q": ev(q), "Q_spread": float(np.sqrt(max(0.0, ev(q @ q) - ev(q) ** 2))),
            "V": ev(volume_operator()),
            "shape_bloch": float(np.hypot(ev(frame[0]), ev(frame[1])))}


def correlation_matrix(rho_ab: np.ndarray, ops_a: list, ops_b: list) -> np.ndarray:
    '''
    Connected correlations T_ij = <A_i (x) B_j> - <A_i><B_j> of two nodes;
    rho_ab is ordered with node a first (normalised here).
    '''
    rho_ab = np.asarray(rho_ab) / np.trace(rho_ab).real
    da, db = ops_a[0].shape[0], ops_b[0].shape[0]
    r = rho_ab.reshape(da, db, da, db)
    ra, rb = np.einsum('ijkj->ik', r), np.einsum('ijil->jl', r)
    return np.array([[np.real(np.trace(rho_ab @ np.kron(A, B)))
                      - np.real(np.trace(ra @ A)) * np.real(np.trace(rb @ B))
                      for B in ops_b] for A in ops_a])


def geometric_correlations_from_rho(rho_ab: np.ndarray) -> dict:
    '''
    Leg-order-independent geometric correlations of two j = 1/2 tetrahedra,
    from their 4x4 density matrix, in frame units (each frame operator has
    eigenvalues +-1, so every number is at most 1):

        shape_shape:   the two singular values of the shape-shape block
                       (correlation of the dihedral angles);
        volume_volume: |T_22|, correlation of the orientations (sign of Q);
        mixed:         norm of the shape-volume blocks.
    '''
    f = geometric_frame()
    t = correlation_matrix(rho_ab, list(f), list(f))
    sv = np.linalg.svd(t[:2, :2], compute_uv=False)
    return {"shape_shape": [float(sv[0]), float(sv[1])],
            "volume_volume": float(abs(t[2, 2])),
            "mixed": float(np.sqrt(np.sum(t[:2, 2] ** 2) + np.sum(t[2, :2] ** 2)))}


def dihedral_correlation_from_rho(rho_ab: np.ndarray, slots_a: tuple[int, int],
                                  slots_b: tuple[int, int]) -> float:
    '''
    Covariance <cos theta (x) cos theta'> - <cos theta><cos theta'> of the
    dihedral angle between slots slots_a of node a and slots_b of node b
    (rho_ab ordered with node a first).
    '''
    return float(correlation_matrix(rho_ab, [cos_dihedral_operator(*slots_a)],
                                    [cos_dihedral_operator(*slots_b)])[0, 0])


def oriented_volume_correlation_from_rho(rho_ab: np.ndarray,
                                         slots_a: tuple[int, int, int] = (0, 1, 2),
                                         slots_b: tuple[int, int, int] = (0, 1, 2)) -> float:
    '''Covariance of the oriented volumes Q of nodes a and b (sign depends on the slots).'''
    return float(correlation_matrix(rho_ab, [oriented_volume_operator(slots_a)],
                                    [oriented_volume_operator(slots_b)])[0, 0])


# --------------------------------------------------------------------------
# networks
# --------------------------------------------------------------------------
def _invariant(quantity: str):
    if quantity not in _QUANTITIES:
        raise ValueError(f"quantity must be one of {_QUANTITIES}, got {quantity!r}")
    if quantity == "shape":
        return lambda r: geometric_correlations_from_rho(r)["shape_shape"][0]
    if quantity == "volume":
        return lambda r: geometric_correlations_from_rho(r)["volume_volume"]
    return geometric_correlations_from_rho


def geometric_structure(net: qtn.TensorNetwork, G: nx.Graph, quantity: str = "all",
                        full: bool = False, symmetric: bool = False, optimize=None,
                        dense_max_n: int = 27, ask_before_contract: bool = False,
                        progbar: bool = False) -> dict:
    '''
    Geometric correlations of node pairs (j = 1/2), with the pairs, keys and
    options of the MI / concurrence functions (entanglement.pair_structure).

    Args:
        net (qtn.TensorNetwork): network for |Psi> (see network.partial_trace).
        G (nx.Graph or nx.MultiGraph): probed graph.
        quantity (str): "shape" (largest shape-shape singular value),
            "volume" (|orientation correlation|) or "all" (the dict of
            geometric_correlations_from_rho).
        full (bool): all node pairs instead of adjacent pairs.
        symmetric (bool): one RDM per pair orbit of Aut(G); exact, because
            the returned quantities do not depend on the leg order.
        optimize (str or cotengra optimizer): contraction path (default:
            get_path_optimizer()).
        dense_max_n (int): contract the dense state once if N <= dense_max_n,
            otherwise one network contraction per pair RDM.
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
    Returns:
        dict: pair -> float ("shape", "volume") or dict ("all").
    '''
    return pair_structure(net, G, _invariant(quantity), full=full, symmetric=symmetric,
                          optimize=optimize, dense_max_n=dense_max_n,
                          ask_before_contract=ask_before_contract, progbar=progbar)


def geometric_structure_from_graph(G: nx.Graph, quantity: str = "all", full: bool = False,
                                   symmetric: bool = False, optimize=None,
                                   dense_max_n: int = 27, ask_before_contract: bool = False,
                                   progbar: bool = False, simplify: bool = False) -> dict:
    '''
    geometric_structure for the FLAT state (j=1/2, trivial holonomy) on G.
    Convenience wrapper: builds the network (simplify as in
    network.flat_network) and calls geometric_structure.
    '''
    net = flat_network(G, simplify=simplify)
    return geometric_structure(net, G, quantity=quantity, full=full, symmetric=symmetric,
                               optimize=optimize, dense_max_n=dense_max_n,
                               ask_before_contract=ask_before_contract, progbar=progbar)


def dihedral_correlation(net: qtn.TensorNetwork, G: nx.Graph, v: int, links_v: tuple,
                         w: int, links_w: tuple, pairs: list = None, optimize=None,
                         dense_max_n: int = 27, ask_before_contract: bool = False,
                         progbar: bool = False) -> float:
    '''
    Covariance of the dihedral angle between links links_v = (e1, e2) at node
    v and the one between links_w = (f1, f2) at node w (links as yielded by
    G.edges(), either orientation; (u, v, key) for parallel links).

    Args:
        net (qtn.TensorNetwork): network for |Psi>, wired as `pairs`.
        G (nx.Graph or nx.MultiGraph): the graph.
        v (int): first node.
        links_v (tuple): two links at v.
        w (int): second node (distinct from v).
        links_w (tuple): two links at w.
        pairs (list): leg-index pairs of the wiring (default: flat_network's).
        optimize (str or cotengra optimizer): contraction path.
        dense_max_n (int): dense state if N <= dense_max_n.
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
    Returns:
        float: <cos theta_v cos theta_w> - <cos theta_v><cos theta_w>.
    '''
    if v == w:
        raise ValueError("dihedral_correlation needs two distinct nodes")
    slots = link_slots(G, pairs)
    def two_slots(node, links):
        s1 = _slot_of(slots[node], node, links[0])
        s2 = [s for s in _slot_of(slots[node], node, links[1]) if s not in s1[:1]]
        if not s2:
            raise ValueError(f"links {links} do not occupy two slots of node {node}")
        return s1[0], s2[0]
    sv, sw = two_slots(v, links_v), two_slots(w, links_w)
    rho = _rho_fn(net, G.number_of_nodes(), dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)
    a, b = sorted((v, w))
    r = rho([a, b])
    sa, sb = (sv, sw) if a == v else (sw, sv)
    return dihedral_correlation_from_rho(r, sa, sb)


def node_geometry_structure(net: qtn.TensorNetwork, G: nx.Graph, optimize=None,
                            dense_max_n: int = 27, ask_before_contract: bool = False,
                            progbar: bool = False) -> dict[int, dict]:
    '''
    node_geometry of every node (single-node RDMs traced from the pair RDMs
    of adjacent pairs, as for the single-node entropies; a single-node
    contraction only for nodes on no pair).
    '''
    N = G.number_of_nodes()
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar)
    out = {}
    for u, v in adjacent_pairs(G):
        a, b = sorted((u, v))
        if a in out and b in out:
            continue
        r = rho([a, b])
        for node, pos in ((a, 0), (b, 1)):
            if node not in out:
                out[node] = node_geometry(reduce_rho(r, [pos], n_sites=2))
    for node in range(N):
        if node not in out:
            out[node] = node_geometry(rho([node]))
    return dict(sorted(out.items()))
