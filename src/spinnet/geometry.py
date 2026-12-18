r"""
Geometry of the quantum tetrahedra: dihedral angles, volume and their
correlations between nodes.

A 4-valent node whose links carry spin $j$ is a quantum tetrahedron: the four
face normals are the SU(2) generators $\vec J_1,\dots,\vec J_4$ of its legs
(face areas proportional to $\sqrt{j(j+1)}$), closed by
$\vec J_1+\vec J_2+\vec J_3+\vec J_4=0$ on the intertwiner space. Geometric
operators are SU(2)-invariant functions of the $\vec J_a$, so they act on the
intertwiner (the node's qubit for $j=\tfrac12$):

- dihedral angle between faces $a$ and $b$ (interior angle),
  $\cos\theta_{ab} = -\vec J_a\cdot\vec J_b/(j(j+1))$.
  The regular tetrahedron has $\cos\theta=\tfrac13$; on the maximally mixed
  intertwiner state the mean is $\tfrac13$ for every pair. By closure,
  $\vec J_a\cdot\vec J_b=\vec J_c\cdot\vec J_d$ for complementary pairs: three
  independent operators, summing to a multiple of the identity -- their
  traceless parts span the SHAPE plane (for $j=\tfrac12$ a plane of qubit
  observables).
- oriented volume $Q=\vec J_a\cdot(\vec J_b\times\vec J_c)$ (sign = orientation,
  "chirality"), volume $V=\tfrac{\sqrt2}{3}\sqrt{|Q|}$, in units of
  $(8\pi\gamma\ell_P^2)^{3/2}$.
  For $j=\tfrac12$, $|Q|$ is a multiple of the identity ($Q$ has eigenvalues
  $\pm q$), so $V$ is sharp and its correlations vanish identically: the
  nontrivial "volume" correlation of $j=\tfrac12$ nodes is that of $Q$.

Leg slots. Operators are defined per leg slot of a node (0..3). For the flat
state of `network.flat_network` slots are assigned by `network.edges_to_pairs`
in edge-list order; `link_slots(G)` returns that assignment so that a dihedral
angle can be asked for "between links $e$ and $f$ at node $v$".

Invariants. Relabelling the legs of a node acts on its qubit by the 2-dim
irrep of $S_3$: an orthogonal map of the shape plane and a sign on the $Q$ axis.
Hence, for the connected correlation matrix of two nodes in the frame
($E_0, E_1$: shape plane, $E_2$: $Q$ axis; `geometric_frame`), the singular
values of the shape-shape block, $|T_{22}|$ (orientation correlation) and the
norm of the mixed blocks do not depend on the edge order and are constant on
$\mathrm{Aut}(G)$ pair orbits; `geometric_structure` returns these and allows
`symmetric=True`. Slot-specific quantities (a given dihedral angle, the signed
$Q$ correlation) depend on the slot assignment and are computed on the plain
path only.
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
    r'''
    Spin-$j$ generators $(J_x, J_y, J_z)$, dimension $2j+1$, basis
    $m=j, j-1, \dots, -j$.

    Args:
        two_j (int): twice the spin, `two_j >= 1` (default 1, $j=\tfrac12$).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: `(Jx, Jy, Jz)`, each of shape
            `(2j+1, 2j+1)` in the basis $m=j,\dots,-j$ (Condon-Shortley phases,
            $J_x$ real, $J_y$ complex, $J_z$ diagonal).
    '''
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
    r'''
    Embed a single-leg operator into the space of the four legs of a node.

    Args:
        slot (int): leg slot (0..3) the operator acts on.
        op (np.ndarray): $d\times d$ operator on that leg.
        d (int): leg dimension, $2j+1$.

    Returns:
        np.ndarray: $d^4\times d^4$ matrix, identity on the other legs (Kronecker
            product with slot 0 as the most significant factor).
    '''
    mats = [np.eye(d)] * 4
    mats[slot] = op
    out = mats[0]
    for x in mats[1:]:
        out = np.kron(out, x)
    return out


def _intertwiner(iota, two_j):
    r'''
    Intertwiner tensor as a matrix from the four legs to the intertwiner space.

    Args:
        iota (np.ndarray or None): intertwiner tensor, shape `(n_k, d, d, d, d)`;
            None for `tensors.get_iota()` ($j=\tfrac12$).
        two_j (int): twice the spin of the four legs (`d = two_j + 1`).

    Returns:
        tuple[np.ndarray, int]: (matrix of shape `(n_k, d**4)`, `d`).

    Raises:
        ValueError: if the leg dimensions of `iota` do not match `two_j`.
    '''
    iota = get_iota() if iota is None else np.asarray(iota)
    d = two_j + 1
    if iota.shape[1:] != (d, d, d, d):
        raise ValueError(f"iota has leg dimensions {iota.shape[1:]}, expected ({d},)*4 for "
                         f"two_j = {two_j}")
    return iota.reshape(iota.shape[0], d ** 4), d


def _project(op: np.ndarray, iota, two_j) -> np.ndarray:
    r'''
    Restrict an operator on the four legs to the intertwiner space.

    Args:
        op (np.ndarray): $d^4\times d^4$ operator on the four legs.
        iota (np.ndarray or None): intertwiner tensor (see `_intertwiner`).
        two_j (int): twice the spin of the four legs.

    Returns:
        np.ndarray: $n_k\times n_k$ matrix $\langle k|\,\mathrm{op}\,|k'\rangle$
            in the intertwiner basis.

    Caveats:
        - It is the restriction only if the $k$-components of `iota` are
          orthonormal.
    '''
    m, _ = _intertwiner(iota, two_j)
    return m.conj() @ op @ m.T


def _check_slots(*slots):
    '''
    Validate leg slots.

    Args:
        *slots (int): leg slots to check.

    Raises:
        ValueError: if a slot is not in 0..3 or two slots coincide.
    '''
    for s in slots:
        if s not in (0, 1, 2, 3):
            raise ValueError(f"leg slots are 0..3, got {s}")
    if len(set(slots)) != len(slots):
        raise ValueError(f"leg slots must be distinct, got {slots}")


@lru_cache(maxsize=None)
def _dot_default(a: int, b: int) -> np.ndarray:
    r'''
    Cached $\vec J_a\cdot\vec J_b$ for $j=\tfrac12$ and the bundled intertwiner.

    Args:
        a (int): leg slot (0..3).
        b (int): another leg slot.

    Returns:
        np.ndarray: $2\times2$ operator on the node qubit (see `dot_operator`).

    Caveats:
        - Returns the cached array itself: do not modify it in place.
    '''
    return dot_operator(a, b, iota=get_iota(), two_j=1)


def dot_operator(a: int, b: int, iota: np.ndarray = None, two_j: int = 1) -> np.ndarray:
    r'''
    $\vec J_a\cdot\vec J_b$ on the intertwiner space (Hermitian, dimension =
    number of intertwiners; $2\times2$ for $j=\tfrac12$).

    Args:
        a (int): leg slot (0..3).
        b (int): another leg slot.
        iota (np.ndarray): intertwiner tensor, shape `(n_k, d, d, d, d)` with
            orthonormal $k$-components (default: `tensors.get_iota()`,
            $j=\tfrac12$; for other spins e.g.
            `engine.Wigner4j(j, j, j, j).tensor_numeric()`).
        two_j (int): twice the spin of the four legs (`d = two_j + 1`);
            default 1 ($j=\tfrac12$).

    Returns:
        np.ndarray: $n_k\times n_k$ Hermitian matrix in the intertwiner basis of
            `iota` ($2\times2$ on the node qubit for $j=\tfrac12$).

    Raises:
        ValueError: if a slot is outside 0..3, `a == b`, or the leg dimensions
            of `iota` do not match `two_j`.

    Caveats:
        - Slot-specific: which link sits in slot `a` depends on the edge order
          (`network.edges_to_pairs`); use `link_slots` to map links to slots.
    '''
    _check_slots(a, b)
    _, d = _intertwiner(iota, two_j)
    J = spin_matrices(two_j)
    return _project(sum(_leg_op(a, s, d) @ _leg_op(b, s, d) for s in J), iota, two_j)


def cos_dihedral_operator(a: int, b: int, iota: np.ndarray = None, two_j: int = 1) -> np.ndarray:
    r'''
    Cosine of the (interior) dihedral angle between faces $a$ and $b$,
    $\cos\theta_{ab}=-\,\vec J_a\cdot\vec J_b/(j(j+1))$; $\tfrac13$ for a
    regular tetrahedron. For $j=\tfrac12$ its eigenvalues are $1$ and
    $-\tfrac13$, with mean $\tfrac13$ on the maximally mixed intertwiner state.

    Args:
        a (int): leg slot (0..3).
        b (int): another leg slot.
        iota (np.ndarray): intertwiner tensor (see `dot_operator`); default
            `tensors.get_iota()` ($j=\tfrac12$).
        two_j (int): twice the spin of the four legs (default 1).

    Returns:
        np.ndarray: $n_k\times n_k$ Hermitian matrix in the intertwiner basis
            ($2\times2$ for $j=\tfrac12$).

    Raises:
        ValueError: if a slot is outside 0..3, `a == b`, or the leg dimensions
            of `iota` do not match `two_j`.

    Caveats:
        - Slot-specific: the link in slot `a` depends on the edge order; use
          `link_slots` to address a dihedral angle by its two links.
    '''
    j = two_j / 2
    op = _dot_default(*sorted((a, b))) if iota is None and two_j == 1 \
        else dot_operator(a, b, iota, two_j)
    return -op / (j * (j + 1))


def oriented_volume_operator(slots: tuple[int, int, int] = (0, 1, 2), iota: np.ndarray = None,
                             two_j: int = 1) -> np.ndarray:
    r'''
    Oriented volume $Q=\vec J_a\cdot(\vec J_b\times\vec J_c)$ for slots
    $(a, b, c)$ (Hermitian, traceless; eigenvalues $\pm\sqrt3/4$ for
    $j=\tfrac12$). Any three slots give $\pm Q$: permuting $(a, b, c)$
    multiplies $Q$ by the sign of the permutation, and by closure replacing a
    slot by the fourth one only changes the sign (e.g. $Q(1,2,3)=-Q(0,1,2)$).

    Args:
        slots (tuple[int, int, int]): three distinct leg slots $(a, b, c)$
            (default `(0, 1, 2)`).
        iota (np.ndarray): intertwiner tensor (see `dot_operator`); default
            `tensors.get_iota()` ($j=\tfrac12$).
        two_j (int): twice the spin of the four legs (default 1).

    Returns:
        np.ndarray: $n_k\times n_k$ Hermitian, traceless matrix in the
            intertwiner basis ($2\times2$ for $j=\tfrac12$).

    Raises:
        ValueError: if a slot is outside 0..3, the slots are not distinct, or
            the leg dimensions of `iota` do not match `two_j`.

    Caveats:
        - The sign depends on the slot order and on the edge order that
          assigns links to slots; only $|Q|$ and $Q^2$ are slot-independent.
        - For $j=\tfrac12$, $Q^2=\tfrac{3}{16}$ times the identity: only the
          sign of $Q$ (the orientation) fluctuates.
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
    r'''
    Volume $V=\tfrac{\sqrt2}{3}\sqrt{|Q|}$ of the quantum tetrahedron (units of
    $(8\pi\gamma\ell_P^2)^{3/2}$). For $j=\tfrac12$ it is a multiple of the
    identity. Built from $Q(0,1,2)$; $|Q|$ is the same for any three slots.

    Args:
        iota (np.ndarray): intertwiner tensor (see `dot_operator`); default
            `tensors.get_iota()` ($j=\tfrac12$).
        two_j (int): twice the spin of the four legs (default 1).

    Returns:
        np.ndarray: $n_k\times n_k$ Hermitian, positive semidefinite matrix in
            the intertwiner basis ($2\times2$ for $j=\tfrac12$).

    Raises:
        ValueError: if the leg dimensions of `iota` do not match `two_j`.

    Caveats:
        - For $j=\tfrac12$, $V$ is sharp ($|Q|$ is proportional to the
          identity), so every volume correlation is identically zero;
          correlate $Q$ instead.
    '''
    w, U = np.linalg.eigh(oriented_volume_operator((0, 1, 2), iota, two_j))
    return (U * (np.sqrt(2) / 3 * np.sqrt(np.abs(w)))) @ U.conj().T


@lru_cache(maxsize=1)
def _frame_default():
    r'''
    Cached `geometric_frame` for $j=\tfrac12$ and the bundled intertwiner.

    Returns:
        np.ndarray: shape `(3, 2, 2)`, the frame $E_0, E_1, E_2$.

    Caveats:
        - Returns the cached array itself: do not modify it in place.
    '''
    return _frame(get_iota(), 1)


def _frame(iota, two_j):
    r'''
    Build the geometric frame: $E_0$ from the traceless part of
    $\vec J_0\cdot\vec J_1$, $E_2$ from $Q(0,1,2)$, $E_1=-\tfrac{i}{2}[E_2,E_0]$,
    each normalised to $\operatorname{Tr}(E_i^2)/2=1$.

    Args:
        iota (np.ndarray or None): intertwiner tensor (see `dot_operator`).
        two_j (int): twice the spin of the four legs.

    Returns:
        np.ndarray: shape `(3, 2, 2)`, the frame $E_0, E_1, E_2$.

    Raises:
        ValueError: if the intertwiner space is not 2-dimensional
            ($j\ne\tfrac12$), or the leg dimensions of `iota` do not match
            `two_j`.
    '''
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
    r'''
    Orthonormal frame of traceless qubit observables, $E_0, E_1, E_2$ with
    $E_i^2=1$ and $\operatorname{Tr}(E_iE_j)/2=\delta_{ij}$: $E_0, E_1$ span the
    shape (dihedral-angle) plane, $E_2$ is the oriented-volume axis.
    $j=\tfrac12$ only. $E_0$ is the normalised traceless part of
    $\vec J_0\cdot\vec J_1$, $E_2$ is $Q(0,1,2)$ normalised,
    $E_1=-\tfrac{i}{2}[E_2,E_0]$.

    Args:
        iota (np.ndarray): intertwiner tensor (see `dot_operator`); default
            `tensors.get_iota()`.
        two_j (int): twice the spin of the four legs (default 1).

    Returns:
        np.ndarray: shape `(3, 2, 2)`, the Hermitian operators $E_0, E_1, E_2$
            on the node qubit.

    Raises:
        ValueError: if the intertwiner space is not 2-dimensional (any
            $j\ne\tfrac12$), or the leg dimensions of `iota` do not match
            `two_j`.

    Caveats:
        - $j=\tfrac12$ only: for $j\ge1$ the intertwiner space is not a qubit.
        - The frame refers to slots 0, 1, 2: relabelling the legs rotates or
          reflects $E_0, E_1$ and flips the sign of $E_2$; only the invariants
          of `geometric_correlations_from_rho` are independent of this.
        - With the defaults the cached array itself is returned: do not modify
          it in place.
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
        pairs (list[tuple[int, int]]): leg-index pairs (`4*node + slot`) of the
            links in `G.edges()` order, if the network was wired differently
            (e.g. `spec["pairs"]` of `circuits.build_circuit`). Default: the
            wiring of `network.flat_network`, i.e. `network.edges_to_pairs`.

    Returns:
        dict[int, list]: node -> list of 4 entries, slot `s` -> the link at
            that slot, as yielded by `G.edges()` (`(u, v)`, or `(u, v, key)`
            for a MultiGraph). A self-loop appears in two slots.

    Caveats:
        - Pass `pairs` for a network not wired by `network.edges_to_pairs`
          (e.g. `spec["pairs"]` of `circuits.build_circuit`); the default
          assignment would silently give the wrong slots there.
        - Nodes must be labelled 0..N-1, and `pairs` must be in `G.edges()`
          order (they are zipped with the links).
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
    '''
    Slots of node `v` occupied by a link.

    Args:
        slots_v (list): `link_slots(G)[v]`, the link at each slot of `v`.
        v (int): the node (for the error message).
        link (tuple): `(u, w)` in either orientation, matching every parallel
            link between `u` and `w`; or `(u, w, key)` exactly as yielded by
            `G.edges(keys=True)`.

    Returns:
        list[int]: the matching slots in increasing order (several for a
            self-loop or for a bare `(u, w)` on parallel links).

    Raises:
        ValueError: if the link is not at node `v`.
    '''
    found = [s for s, e in enumerate(slots_v) if e is not None and
             (tuple(e) == tuple(link) or (len(link) == 2 and tuple(e[:2]) in (tuple(link), tuple(link)[::-1])))]
    if not found:
        raise ValueError(f"link {link} is not at node {v}")
    return found


# --------------------------------------------------------------------------
# from density matrices
# --------------------------------------------------------------------------
def node_geometry(rho_v: np.ndarray) -> dict:
    r'''
    Mean geometry of one $j=\tfrac12$ tetrahedron from its $2\times2$ reduced
    density matrix (normalised here): $\langle\cos\theta_{ab}\rangle$ for the
    six slot pairs, $\langle Q\rangle$, its spread $\Delta Q$,
    $\langle V\rangle$, and the length of the shape Bloch vector (0: the
    dihedral angles are those of the regular tetrahedron on average).

    Args:
        rho_v (np.ndarray): $2\times2$ density matrix of the node qubit, in the
            basis of `tensors.get_iota()` (any positive trace; normalised here).

    Returns:
        dict: `"cos_dihedral"` -> {`(a, b)`: $\langle\cos\theta_{ab}\rangle$}
            for slot pairs $a<b$, `"Q"` -> $\langle Q(0,1,2)\rangle$,
            `"Q_spread"` -> $\Delta Q$, `"V"` -> $\langle V\rangle$,
            `"shape_bloch"` -> length of the $(E_0, E_1)$ Bloch component,
            all floats.

    Caveats:
        - $j=\tfrac12$ only (default operators).
        - `"cos_dihedral"` and the sign of `"Q"` refer to leg slots, hence
          depend on the edge order; `"V"` is the same constant for every state.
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
    r'''
    Connected correlations
    $T_{ij}=\langle A_i\otimes B_j\rangle-\langle A_i\rangle\langle B_j\rangle$
    of two nodes; `rho_ab` is ordered with node $a$ first (normalised here).

    Args:
        rho_ab (np.ndarray): $(d_ad_b)\times(d_ad_b)$ density matrix of nodes
            $a$ and $b$, node $a$ first (any positive trace).
        ops_a (list[np.ndarray]): Hermitian $d_a\times d_a$ operators on node $a$.
        ops_b (list[np.ndarray]): Hermitian $d_b\times d_b$ operators on node $b$.

    Returns:
        np.ndarray: real matrix of shape `(len(ops_a), len(ops_b))`.

    Caveats:
        - Only real parts of the expectations are kept, so the operators
          must be Hermitian.
        - The RDMs of `partial_trace` / `rdm_structure` put the lower node
          label first; swap `ops_a` and `ops_b` if node $a$ is the higher one.
    '''
    rho_ab = np.asarray(rho_ab) / np.trace(rho_ab).real
    da, db = ops_a[0].shape[0], ops_b[0].shape[0]
    r = rho_ab.reshape(da, db, da, db)
    ra, rb = np.einsum('ijkj->ik', r), np.einsum('ijil->jl', r)
    return np.array([[np.real(np.trace(rho_ab @ np.kron(A, B)))
                      - np.real(np.trace(ra @ A)) * np.real(np.trace(rb @ B))
                      for B in ops_b] for A in ops_a])


def geometric_correlations_from_rho(rho_ab: np.ndarray) -> dict:
    r'''
    Leg-order-independent geometric correlations of two $j=\tfrac12$
    tetrahedra, from their $4\times4$ density matrix, in frame units (each
    frame operator has eigenvalues $\pm1$, so `shape_shape` and
    `volume_volume` are at most 1 and `mixed` at most $\sqrt2$):

    - `shape_shape`: the two singular values of the shape-shape block
      (correlation of the dihedral angles);
    - `volume_volume`: $|T_{22}|$, correlation of the orientations (sign of
      $Q$);
    - `mixed`: norm of the shape-volume blocks.

    All three are unchanged by relabelling the legs of either node and by
    swapping the two nodes.

    Args:
        rho_ab (np.ndarray): $4\times4$ density matrix of two $j=\tfrac12$
            nodes (any positive trace; normalised here).

    Returns:
        dict: `{"shape_shape": [s0, s1], "volume_volume": float, "mixed": float}`,
            with `[s0, s1]` in descending order.

    Caveats:
        - $j=\tfrac12$ only, in the basis of `tensors.get_iota()` (the default
          `geometric_frame`).
    '''
    f = geometric_frame()
    t = correlation_matrix(rho_ab, list(f), list(f))
    sv = np.linalg.svd(t[:2, :2], compute_uv=False)
    return {"shape_shape": [float(sv[0]), float(sv[1])],
            "volume_volume": float(abs(t[2, 2])),
            "mixed": float(np.sqrt(np.sum(t[:2, 2] ** 2) + np.sum(t[2, :2] ** 2)))}


def dihedral_correlation_from_rho(rho_ab: np.ndarray, slots_a: tuple[int, int],
                                  slots_b: tuple[int, int]) -> float:
    r'''
    Covariance
    $\langle\cos\theta\otimes\cos\theta'\rangle-\langle\cos\theta\rangle\langle\cos\theta'\rangle$
    of the dihedral angle between slots `slots_a` of node $a$ and `slots_b` of
    node $b$ (`rho_ab` ordered with node $a$ first).

    Args:
        rho_ab (np.ndarray): $4\times4$ density matrix, node $a$ first (any
            positive trace; normalised here).
        slots_a (tuple[int, int]): two distinct leg slots of node $a$.
        slots_b (tuple[int, int]): two distinct leg slots of node $b$.

    Returns:
        float: $\langle\cos\theta_a\cos\theta_b\rangle-\langle\cos\theta_a\rangle\langle\cos\theta_b\rangle$.

    Raises:
        ValueError: if a slot is outside 0..3 or the two slots coincide.

    Caveats:
        - Slot-specific: depends on the edge order, so it is not constant on
          $\mathrm{Aut}(G)$ pair orbits; never broadcast it over orbits.
        - $j=\tfrac12$ only (default operators).
    '''
    return float(correlation_matrix(rho_ab, [cos_dihedral_operator(*slots_a)],
                                    [cos_dihedral_operator(*slots_b)])[0, 0])


def oriented_volume_correlation_from_rho(rho_ab: np.ndarray,
                                         slots_a: tuple[int, int, int] = (0, 1, 2),
                                         slots_b: tuple[int, int, int] = (0, 1, 2)) -> float:
    r'''
    Covariance of the oriented volumes $Q$ of nodes $a$ and $b$ (sign depends
    on the slots).

    Args:
        rho_ab (np.ndarray): $4\times4$ density matrix, node $a$ first (any
            positive trace; normalised here).
        slots_a (tuple[int, int, int]): slots defining $Q$ at node $a$ (default
            `(0, 1, 2)`).
        slots_b (tuple[int, int, int]): slots defining $Q$ at node $b$ (default
            `(0, 1, 2)`).

    Returns:
        float: $\langle Q_aQ_b\rangle-\langle Q_a\rangle\langle Q_b\rangle$.

    Raises:
        ValueError: if a slot is outside 0..3 or the slots are not distinct.

    Caveats:
        - The sign flips with odd permutations of the slots and depends on the
          edge order; its absolute value is `geometric_correlations_from_rho`'s
          `volume_volume` times $\tfrac{3}{16}$.
        - $j=\tfrac12$ only (default operators).
    '''
    return float(correlation_matrix(rho_ab, [oriented_volume_operator(slots_a)],
                                    [oriented_volume_operator(slots_b)])[0, 0])


# --------------------------------------------------------------------------
# networks
# --------------------------------------------------------------------------
def _invariant(quantity: str):
    r'''
    The pair function behind `geometric_structure`.

    Args:
        quantity (str): "shape", "volume" or "all".

    Returns:
        callable: $4\times4$ density matrix -> largest shape-shape singular
            value ("shape"), `volume_volume` ("volume") or the full dict ("all").

    Raises:
        ValueError: for any other `quantity`.
    '''
    if quantity not in _QUANTITIES:
        raise ValueError(f"quantity must be one of {_QUANTITIES}, got {quantity!r}")
    if quantity == "shape":
        return lambda r: geometric_correlations_from_rho(r)["shape_shape"][0]
    if quantity == "volume":
        return lambda r: geometric_correlations_from_rho(r)["volume_volume"]
    return geometric_correlations_from_rho


def geometric_structure(net: qtn.TensorNetwork, G: nx.Graph, quantity: str = "all",
                        full: bool = False, symmetric: bool = False, optimize=None,
                        dense_max_n: int | str = "auto", ask_before_contract: bool = False,
                        progbar: bool = False) -> dict:
    r'''
    Geometric correlations of node pairs ($j=\tfrac12$), with the pairs, keys
    and options of the MI / concurrence functions
    (`entanglement.pair_structure`).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see
            `network.partial_trace`).
        G (nx.Graph or nx.MultiGraph): probed graph.
        quantity (str): "shape" (largest shape-shape singular value),
            "volume" ($|T_{22}|$, the absolute orientation correlation) or
            "all" (the dict of `geometric_correlations_from_rho`).
        full (bool): all node pairs instead of adjacent pairs.
        symmetric (bool): one RDM per pair orbit of $\mathrm{Aut}(G)$; exact
            for the flat state, because the returned quantities do not depend
            on the leg order. Warns for a network with holonomies.
        optimize (str or cotengra optimizer): contraction path (default:
            `get_path_optimizer()`).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.

    Returns:
        dict: pair -> float ("shape", "volume") or dict ("all"); keys are the
            pairs as `network.adjacent_pairs` yields them (`G.edges()`
            orientation), or all node pairs with `full`.

    Raises:
        ValueError: if `quantity` is not "shape", "volume" or "all".

    Caveats:
        - `symmetric=True` is wrong in general with holonomies
          ($\mathrm{Aut}(G)$ of the bare graph); use the plain path for such
          networks.
        - $j=\tfrac12$ only, with the default intertwiner of
          `network.flat_network`.
    '''
    return pair_structure(net, G, _invariant(quantity), full=full, symmetric=symmetric,
                          optimize=optimize, dense_max_n=dense_max_n,
                          ask_before_contract=ask_before_contract, progbar=progbar)


def geometric_structure_from_graph(G: nx.Graph, quantity: str = "all", full: bool = False,
                                   symmetric: bool = False, optimize=None,
                                   dense_max_n: int | str = "auto", ask_before_contract: bool = False,
                                   progbar: bool = False, simplify: bool = False) -> dict:
    r'''
    `geometric_structure` for the FLAT state ($j=\tfrac12$, trivial holonomy)
    on `G`. Convenience wrapper: builds the network (`simplify` as in
    `network.flat_network`) and calls `geometric_structure`.

    Args:
        G (nx.Graph or nx.MultiGraph): 4-regular graph, nodes 0..N-1.
        quantity (str): "shape", "volume" or "all" (default).
        full (bool): all node pairs instead of adjacent pairs.
        symmetric (bool): one RDM per pair orbit of $\mathrm{Aut}(G)$ (exact
            here).
        optimize (str or cotengra optimizer): contraction path (default:
            `get_path_optimizer()`).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.
        simplify (bool): simplify the network before contracting (passed to
            `network.flat_network`).

    Returns:
        dict: pair -> float ("shape", "volume") or dict ("all"), as
            `geometric_structure`.

    Raises:
        ValueError: if `quantity` is not "shape", "volume" or "all".
    '''
    net = flat_network(G, simplify=simplify)
    return geometric_structure(net, G, quantity=quantity, full=full, symmetric=symmetric,
                               optimize=optimize, dense_max_n=dense_max_n,
                               ask_before_contract=ask_before_contract, progbar=progbar)


def dihedral_correlation(net: qtn.TensorNetwork, G: nx.Graph, v: int, links_v: tuple,
                         w: int, links_w: tuple, pairs: list = None, optimize=None,
                         dense_max_n: int | str = "auto", ask_before_contract: bool = False,
                         progbar: bool = False) -> float:
    r'''
    Covariance of the dihedral angle between links `links_v = (e1, e2)` at
    node `v` and the one between links `links_w = (f1, f2)` at node `w` (links
    as yielded by `G.edges()`; `(u, v)` in either orientation, `(u, v, key)`
    for parallel links, exactly as `G.edges(keys=True)` yields it).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$, wired as `pairs`.
        G (nx.Graph or nx.MultiGraph): the graph.
        v (int): first node.
        links_v (tuple): two links at `v`.
        w (int): second node (distinct from `v`).
        links_w (tuple): two links at `w`.
        pairs (list): leg-index pairs of the wiring (default: `flat_network`'s,
            i.e. `network.edges_to_pairs`).
        optimize (str or cotengra optimizer): contraction path (default:
            `get_path_optimizer()`).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.

    Returns:
        float: $\langle\cos\theta_v\cos\theta_w\rangle-\langle\cos\theta_v\rangle\langle\cos\theta_w\rangle$.

    Raises:
        ValueError: if `v == w`, a link is not at its node, or the two links do
            not occupy two distinct slots of the node.

    Caveats:
        - Slot-specific: plain path only, no symmetric option; the value is
          not constant on $\mathrm{Aut}(G)$ pair orbits.
        - Pass `pairs` (e.g. `spec["pairs"]` of `circuits.build_circuit`) for a
          network not wired by `network.edges_to_pairs`.
        - A bare `(u, v)` on parallel links matches the first matching slot
          (the next one for the second link); give `(u, v, key)` to pick a
          specific link. A reversed
          `(v, u, key)` is not recognised.
        - With an integer `dense_max_n` $\ge N$ the whole $2^N$ state is
          contracted for one pair ("auto" weighs that against one network
          contraction).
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
    a, b = sorted((v, w))
    rho = _rho_fn(net, G.number_of_nodes(), dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar,
                  subsets=[(a, b)])
    r = rho([a, b])
    sa, sb = (sv, sw) if a == v else (sw, sv)
    return dihedral_correlation_from_rho(r, sa, sb)


def node_geometry_structure(net: qtn.TensorNetwork, G: nx.Graph, optimize=None,
                            dense_max_n: int | str = "auto", ask_before_contract: bool = False,
                            progbar: bool = False) -> dict[int, dict]:
    r'''
    `node_geometry` of every node (single-node RDMs traced from the pair RDMs
    of adjacent pairs, as for the single-node entropies; a single-node
    contraction only for nodes on no pair).

    Args:
        net (qtn.TensorNetwork): network for $|\Psi\rangle$ (see
            `network.partial_trace`).
        G (nx.Graph or nx.MultiGraph): the graph, nodes 0..N-1.
        optimize (str or cotengra optimizer): contraction path (default:
            `get_path_optimizer()`).
        dense_max_n (int or "auto"): RDM strategy (see `entropy._rho_fn`):
            "auto" (default) picks the dense state or one network
            contraction per RDM from their contraction costs; an integer
            uses the dense state exactly when $N$ is at most `dense_max_n`
            (0 forces the network path).
        ask_before_contract (bool): print the contraction cost and ask first.
        progbar (bool): show a progress bar during the contraction.

    Returns:
        dict[int, dict]: node -> `node_geometry` dict, sorted by node.

    Caveats:
        - Slot-specific (`"cos_dihedral"` per slot pair, sign of `"Q"`):
          depends on the edge order; plain path only.
        - $j=\tfrac12$ only, in the basis of `tensors.get_iota()`.
    '''
    N = G.number_of_nodes()
    # Pairs needed to cover every node once (the same pairs as before the
    # strategy choice, which needs them up front).
    needed, covered = [], set()
    for u, v in adjacent_pairs(G):
        a, b = sorted((u, v))
        if a not in covered or b not in covered:
            needed.append((a, b))
            covered |= {a, b}
    rho = _rho_fn(net, N, dense_max_n, optimize,
                  ask_before_contract=ask_before_contract, progbar=progbar,
                  subsets=needed)
    out = {}
    for a, b in needed:
        r = rho([a, b])
        for node, pos in ((a, 0), (b, 1)):
            if node not in out:
                out[node] = node_geometry(reduce_rho(r, [pos], n_sites=2))
    for node in range(N):
        if node not in out:
            out[node] = node_geometry(rho([node]))
    return dict(sorted(out.items()))
