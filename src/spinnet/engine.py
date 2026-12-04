"""
General symbolic + numeric spin-network tensor engine (arbitrary spins and
holonomies). Requires sympy (optional dependency: `spinnet[engine]`).

Verbatim port of the research module `lqg_tensors.py`; the duplicated
`edges_to_pairs` was removed in favour of the canonical one in
`spinnet.network` (identical leg convention: leg index = 4*node + slot).
"""
from .network import edges_to_pairs

from sympy.physics.wigner import wigner_3j
from sympy import S, Range, MutableDenseNDimArray, sqrt, factorial, conjugate, zeros, Matrix, Expr, Array, flatten
from sympy.sets.sets import imageset
from sympy.core.numbers import Rational, Integer
import numpy as np
import quimb.tensor as qtn
import networkx as nx
import string
from collections import Counter

# 52 single-letter einsum symbols (a-zA-Z).  Used only for *pairwise* einsum
# steps, whose index set is the union of two tensors' indices and therefore small.
_ALPHA = string.ascii_letters


def _pair_einsum(a, sa, b, sb, keep):
    """Contract two object/numeric ndarrays labelled by integer index lists.

    `sa`, `sb` are the integer labels of `a`, `b`; `keep` is the set of labels to
    retain in the output (everything else shared is summed).  A *local* alphabet is
    built over only the indices appearing in `a` and `b`, so a single np.einsum never
    needs more than `len(sa)+len(sb)` distinct symbols -- sidestepping NumPy's global
    52-symbol limit that the interleaved-sublist API hits on large networks.

    Args:
        a (np.ndarray): first tensor (object or numeric dtype).
        sa (list[int]): integer label of every axis of `a`.
        b (np.ndarray): second tensor.
        sb (list[int]): integer label of every axis of `b`.
        keep (set[int]): labels kept as output axes; all others are summed.

    Returns:
        tuple[np.ndarray, list[int]]: the contracted tensor and the labels of
            its axes, in order of first appearance in `sa + sb`.

    Raises:
        ValueError: if `a` and `b` together carry more than 52 distinct labels.
    """
    labels = list(dict.fromkeys(list(sa) + list(sb)))
    if len(labels) > len(_ALPHA):
        raise ValueError(
            f"pairwise contraction needs {len(labels)} indices (> {len(_ALPHA)}); "
            "this network is too large for a dense symbolic einsum")
    sym = {lab: _ALPHA[i] for i, lab in enumerate(labels)}
    out_labels = [l for l in labels if l in keep]
    eq = (''.join(sym[l] for l in sa) + ',' + ''.join(sym[l] for l in sb)
          + '->' + ''.join(sym[l] for l in out_labels))
    return np.einsum(eq, a, b), out_labels


def _contract_labeled(arrays, inputs, output):
    """Fold a labelled tensor network with a greedy path of pairwise einsums.

    `arrays`  : list of ndarrays (object or numeric).
    `inputs`  : list of integer-label lists, one per array.
    `output`  : integer-label list of the desired result axes (in order).

    Each pairwise step uses `_pair_einsum`, so no individual einsum exceeds the
    52-symbol limit; works for arbitrarily many distinct indices across the whole
    network and for symbolic (object) arrays.

    At each step the pair of tensors sharing an index with the smallest result
    is contracted; if no two tensors share an index, the first two are joined
    by an outer product.

    Args:
        arrays (list[np.ndarray]): the tensors; converted to object dtype.
        inputs (list[list[int]]): integer labels of the axes of each array.
        output (list[int]): labels of the result axes, in the desired order.

    Returns:
        np.ndarray: object-dtype array with axes in `output` order (all other
            labels summed).

    Raises:
        ValueError: (from `_pair_einsum`) if a pairwise step needs more than
            52 distinct labels.

    Caveats:
        - Every array is cast to object dtype, so numeric input is contracted
          with Python-object arithmetic (slow) and the result is object dtype.
    """
    arrays = [np.asarray(a, dtype=object) for a in arrays]
    inputs = [list(s) for s in inputs]
    output = list(output)

    size = {}
    for s, a in zip(inputs, arrays):
        for lab, d in zip(s, a.shape):
            size[lab] = d
    out_set = set(output)

    while len(arrays) > 1:
        # how many current tensors contain each label (each counted once per tensor)
        cnt = Counter(lab for s in inputs for lab in set(s))

        def _keep_set(si, sj):
            # a label survives the (i,j) contraction iff it is an output leg or it
            # still appears in some *other* tensor
            return {l for l in (si | sj)
                    if (l in out_set) or (cnt[l] - (l in si) - (l in sj) > 0)}

        best = None  # (result_size, i, j, keep)
        for i in range(len(arrays)):
            si = set(inputs[i])
            for j in range(i + 1, len(arrays)):
                sj = set(inputs[j])
                if si.isdisjoint(sj):
                    continue
                keep = _keep_set(si, sj)
                rsize = 1
                for l in keep:
                    rsize *= size[l]
                if best is None or rsize < best[0]:
                    best = (rsize, i, j, keep)

        if best is None:
            # no shared index left -> disconnected pieces; outer-product the first two
            i, j = 0, 1
            keep = _keep_set(set(inputs[i]), set(inputs[j]))
        else:
            _, i, j, keep = best

        c, sc = _pair_einsum(arrays[i], inputs[i], arrays[j], inputs[j], keep)
        for idx in sorted((i, j), reverse=True):
            arrays.pop(idx)
            inputs.pop(idx)
        arrays.append(c)
        inputs.append(sc)

    arr, lab = arrays[0], inputs[0]
    if lab != output:
        arr = np.transpose(arr, [lab.index(l) for l in output])
    return arr


def contract_network(T, pairs, H=None, n_tensors=None):
    """
    Contract n rank-5 tensors with indices (k, m0, m1, m2, m3), inserting a
    rank-2 link tensor H on every contracted edge:

        sum_{s,t}  T_i[k_i, ..., s, ...]  H_p[s, t]  T_j[k_j, ..., t, ...]

    Args:
        T (array-like or list of array-like): one rank-5 array of shape
            (d,)*5 used for every node, or a list of n such arrays (one per
            node). When a list is given each tensor may have a different
            shape, provided paired m-slot dimensions are consistent. sympy
            Arrays and numpy arrays are accepted.
        pairs (list of (a, b)): one pair of slots per link. Slot s = tensor
            (s//4), m-index (s%4). Every slot must appear exactly once.
        H (None, array or list of arrays): link tensors.
            None -> identity on every edge (requires square slots);
            single (d, d) array -> same H on every edge;
            (n_pairs, d, d) array -> H[p] on pair p;
            list of len(pairs) (d_a, d_b) arrays -> one H per pair, in pair
            order. The first index of H_p contracts with slot a, the second
            with slot b. Default None.
        n_tensors (int or None): number of node tensors; default None infers
            it from len(T) or, for a single T, from the largest slot.

    Returns:
        np.ndarray: numpy object-ndarray of shape (k0, k1, ...) where
            k_i = T_i.shape[0], one axis per node in node order; entries are sympy
            expressions (or Python/numpy numbers for numeric input). Not normalised.

    Raises:
        ValueError: if len(T) conflicts with `n_tensors`; if a tensor is not
            rank 5; if the number of pairs is not 2*n_tensors; if a slot is out
            of range or does not appear exactly once; if H=None meets a
            non-square slot pair; if an H list has the wrong length or an H has
            the wrong shape; or (from `_pair_einsum`) if a pairwise step needs
            more than 52 labels.

    Caveats:
        - The contraction is dense and on object arrays: symbolic cost grows
          fast with the spins and the number of nodes.
    """
    def _to_np(t):
        return np.array(t.tolist(), dtype=object) if isinstance(t, Array) \
               else np.asarray(t, dtype=object)

    # --- 1. coerce T to a list of object ndarrays ---
    if isinstance(T, (list, tuple)):
        T_list = [_to_np(t) for t in T]
        if n_tensors is None:
            n_tensors = len(T_list)
        elif n_tensors != len(T_list):
            raise ValueError(f"len(T)={len(T_list)} conflicts with n_tensors={n_tensors}")
    else:
        T_single = _to_np(T)
        if T_single.ndim != 5:
            raise ValueError(f"T must be rank-5; got ndim={T_single.ndim}")
        pairs = [tuple(p) for p in pairs]
        max_slot = max(max(p) for p in pairs) if pairs else -1
        if n_tensors is None:
            n_tensors = (max_slot + 4) // 4
        T_list = [T_single] * n_tensors

    for i, t in enumerate(T_list):
        if t.ndim != 5:
            raise ValueError(f"T[{i}] must be rank-5; got shape {t.shape}")

    pairs = [tuple(p) for p in pairs]
    n_pairs = len(pairs)

    # --- 2. validate pairing ---
    n_slots = 4 * n_tensors
    if 2 * n_pairs != n_slots:
        raise ValueError(f"need {n_slots//2} pairs for {n_tensors} tensors, got {n_pairs}")
    seen = [0] * n_slots
    for a, b in pairs:
        for s in (a, b):
            if not 0 <= s < n_slots:
                raise ValueError(f"slot {s} out of range [0, {n_slots})")
            seen[s] += 1
    if any(c != 1 for c in seen):
        raise ValueError(f"each slot must appear exactly once; bad: {[i for i,c in enumerate(seen) if c!=1]}")

    # --- 3. coerce H to a per-pair list ---
    def _slot_dim(s):
        return T_list[s // 4].shape[1 + s % 4]

    def _identity(da, db):
        if da != db:
            raise ValueError(f"Cannot build identity for non-square slot pair ({da},{db})")
        eye = np.empty((da, da), dtype=object)
        for i in range(da):
            for j in range(da):
                eye[i, j] = Integer(1) if i == j else Integer(0)
        return eye

    if H is None:
        H_list = [_identity(_slot_dim(a), _slot_dim(b)) for a, b in pairs]
    elif isinstance(H, (list, tuple)):
        if len(H) != n_pairs:
            raise ValueError(f"H list length {len(H)} != n_pairs {n_pairs}")
        H_list = [np.asarray(h, dtype=object) for h in H]
    else:
        h = np.asarray(H, dtype=object)
        H_list = [h[p] for p in range(n_pairs)] if h.ndim == 3 else [h] * n_pairs

    for p, ((a, b), h) in enumerate(zip(pairs, H_list)):
        da, db = _slot_dim(a), _slot_dim(b)
        if h.shape != (da, db):
            raise ValueError(f"H[{p}] shape {h.shape} != expected ({da},{db}) for pair ({a},{b})")

    # --- 4. build integer sublist labels ---
    # k-index of tensor i  -> label i            (free output)
    # pair p, a-side       -> label n_tensors + 2p
    # pair p, b-side       -> label n_tensors + 2p + 1
    slot_label = [None] * n_slots
    for p, (a, b) in enumerate(pairs):
        slot_label[a] = n_tensors + 2 * p
        slot_label[b] = n_tensors + 2 * p + 1

    T_subs = [[i] + [slot_label[4 * i + j] for j in range(4)]
              for i in range(n_tensors)]
    H_subs = [[n_tensors + 2 * p, n_tensors + 2 * p + 1]
              for p in range(n_pairs)]
    out_sub = list(range(n_tensors))

    # --- 5. contract as a greedy sequence of pairwise einsums ---
    # NumPy's einsum maps every index onto a fixed 52-symbol alphabet, so the
    # interleaved-sublist API overflows ("string index out of range") once the
    # network carries > 52 distinct indices (~N >= 11 for 4-valent nodes).  We fold
    # the network with pairwise np.einsum calls that each use only a *local* alphabet
    # over the two tensors involved, keeping every step well under 52 symbols while
    # supporting object/symbolic arrays of arbitrary network size.
    return _contract_labeled(T_list + H_list, T_subs + H_subs, out_sub)

def spins_range(j : int | Integer | Rational) -> list[Rational]:
    '''
    Return list of magnetic numbers for given spin j.
    
    Args:
        j (int or Rational): Spin value (integer or half-integer).

    Returns:
        list of Rational: List of magnetic numbers for given spin j, as sympy
            numbers in ascending order -j, -j+1, ..., j (the index order used by
            every tensor in this module).

    Raises:
        ValueError: If j is not an integer or half-integer.

    Caveats:
        - Half-integers must be sympy Rationals (`S(1)/2`); a Python float
          such as 0.5 raises ValueError.

    Usage examples:
        >>> spins_range(1)
        [-1, 0, 1]
        >>> spins_range(S(3)/2)
        [-3/2, -1/2, 1/2, 3/2]
    '''
    if not (isinstance(j, int) or isinstance(j, Integer) or (isinstance(j, Rational) and j.q == 2)):
        raise ValueError("Spin j must be an integer or half-integer (Rational with denominator 2).")
    return list(imageset(lambda x : x/2, Range(-2*j,2*j+2,2)))

def magnetic_num_to_id(m : int | Integer | Rational, j : int | Integer | Rational) -> int:
    '''
    Return index of magnetic number m in range of spin j.
    
    Args:
        m (int or Rational): Magnetic number.
        j (int or Rational): Spin value (integer or half-integer).

    Returns:
        int: Index of magnetic number m in range of spin j (0 for m = -j,
            2j for m = j; see spins_range).

    Raises:
        ValueError: If m is not in range of spin j, or (from spins_range) if
            j is not an integer or half-integer.

    Caveats:
        - A half-integer m given as a Python float (0.5) is not found in the
          range and raises ValueError; use `S(1)/2`.

    Usage examples:
        >>> magnetic_num_to_id(0, 1)
        1
        >>> magnetic_num_to_id(S(1)/2, S(3)/2)
        2
    '''
    if m not in spins_range(j):
        raise ValueError(f"Magnetic number m={m} is not in range of spin j={j}.")
    for i, _ in enumerate(spins_range(j)):
        if _==m:
            return i

class Wigner4j:
    '''
    Class representing the Wigner 4j-symbol tensor.

    The 4-valent intertwiners in the (j1 j2) coupling channel, labelled by the
    intermediate spin k: iota_k = sum_m sqrt(2k+1) (-1)^(k-m)
    (j1 j2 k; m1 m2 m) (k j3 j4; -m m3 m4). The k-slices are orthonormal, so
    `tensor_numeric()` can serve as `iota` in `geometry` (with `two_j`).
    Constructor arguments are documented in `__init__`.
    '''
    def __init__(self, j1 : int | Integer | Rational, j2 : int | Integer | Rational, j3 : int | Integer | Rational, j4 : int | Integer | Rational) -> None:
        '''
        Initialize the Wigner4j tensor for given spins j1, j2, j3, j4.

        Computes the allowed intermediate spins (`list_k`, `num_k`); the
        tensor itself is built lazily by `tensor_symbolic`.

        Args:
            j1 (int or Rational): spin on leg (slot) 1.
            j2 (int or Rational): spin on leg 2.
            j3 (int or Rational): spin on leg 3.
            j4 (int or Rational): spin on leg 4.

        Raises:
            ValueError: (from `_allowed_k`) if a spin is not an integer or
                half-integer, or is purely symbolic.

        Caveats:
            - Half-integers must be sympy Rationals (`S(1)/2`); Python floats
              make sympy raise ValueError.
            - If no k is allowed (triangle or parity violated), `list_k` is
              empty and `num_k` = 0: there is no intertwiner. This is not an error.
        '''
        self.j1 = j1
        self.j2 = j2
        self.j3 = j3
        self.j4 = j4
        self.list_k = self._allowed_k()
        self.num_k = len(self.list_k)
        self._tensor_symbolic = None
        self._tensor_numeric = None

    def _allowed_k(self) -> list[int | Integer |Rational]:
        """
        Return the list of allowed intermediate spins k for given j1, j2, j3, j4,
        using SymPy numbers (Integer/Rational).

        k runs over the overlap of the triangle ranges |j1-j2| <= k <= j1+j2
        and |j3-j4| <= k <= j3+j4, with j1+j2+k integer.

        Returns:
            list of int | Integer | Rational: List of allowed intermediate spins k,
                ascending; empty if the triangle or parity conditions fail.

        Raises:
            ValueError: if a 2*j is known not to be an integer, or if a spin is
                symbolic (integrality unknown).
        """

        # doubled spins (SymPy expressions)
        A, B, C, D = 2*self.j1, 2*self.j2, 2*self.j3, 2*self.j4

        # Check that doubled spins are integers (i.e. j's are integer or half-integer)
        if any(X.is_integer is False for X in (A, B, C, D)):
            raise ValueError("All j's must be integer or half-integer (so that 2*j is an integer).")

        # If any is not known to be integer/False (e.g. symbolic), we also stop:
        if any(X.is_integer is None for X in (A, B, C, D)):
            raise ValueError("Spins must be given as numeric integer/half-integer (no purely symbolic j).")

        # Triangle ranges in K = 2k
        L = max(abs(A - B), abs(C - D))
        U = min(A + B, C + D)

        # If overlap is empty, no k
        if L > U:
            return []

        # Parity: A+B and C+D must have the same parity
        if (A + B - (C + D)) % 2 != 0:
            return []

        # Required parity for K
        P = (A + B) % 2

        # Adjust L to the smallest K >= L with parity P
        if L % 2 != P:
            L = L + 1
        if L > U:
            return []

        # All allowed doubled spins K
        Ks = Range(L, U + 1, 2)   # step 2 in K

        # Convert to k = K/2
        return [K / 2 for K in Ks]
    
    def tensor_symbolic(self) -> MutableDenseNDimArray:
        '''
        Return the symbolic Wigner 4j-symbol tensor as a MutableDenseNDimArray.
        The tensor has shape (num_k, 2*j1+1, 2*j2+1, 2*j3+1, 2*j4+1). If computed before, return cached version.

        Returns:
            MutableDenseNDimArray: Symbolic Wigner 4j-symbol tensor (exact sympy
                numbers). Axis 0 indexes `list_k`; axes 1-4 are the magnetic numbers
                of legs 1-4 in ascending order (see spins_range).

        Caveats:
            - Cost grows fast with the spins: one pair of sympy `wigner_3j`
              calls per (k, m1..m4, m) combination.
            - The cached array itself is returned (mutable): modifying it
              changes the cache (and `tensor_numeric()` if not computed yet).
        '''
        if self._tensor_symbolic is None:
            tensor_arr = MutableDenseNDimArray(
                self.num_k*(2*self.j1+1)*(2*self.j2+1)*(2*self.j3+1)*(2*self.j4+1) * [0],
                (self.num_k, 2*self.j1+1, 2*self.j2+1, 2*self.j3+1, 2*self.j4+1)
            )
            for kid, k in enumerate(self.list_k):
                for m1id, m1 in enumerate(spins_range(self.j1)):
                    for m2id, m2 in enumerate(spins_range(self.j2)):
                        for m3id, m3 in enumerate(spins_range(self.j3)):
                            for m4id, m4 in enumerate(spins_range(self.j4)):
                                for m in spins_range(k):
                                    tensor_arr[kid, m1id, m2id, m3id, m4id] += sqrt(2*k+1)*(-1)**(k-m)*wigner_3j(self.j1, self.j2, k, m1, m2, m)*wigner_3j(k, self.j3, self.j4, -m, m3, m4)
            self._tensor_symbolic = tensor_arr
        return self._tensor_symbolic
    
    def tensor_numeric(self) -> np.ndarray:
        '''
        Return the numeric Wigner 4j-symbol tensor as a numpy array of dtype float64.
        The tensor has shape (num_k, 2*j1+1, 2*j2+1, 2*j3+1, 2*j4+1). If computed before, return cached version.

        Returns:
            np.ndarray: Numeric Wigner 4j-symbol tensor (real, float64), same
                axis order as `tensor_symbolic`.

        Caveats:
            - The first call builds the symbolic tensor (see `tensor_symbolic`).
        '''
        if self._tensor_numeric is None:
            self._tensor_numeric = np.array(self.tensor_symbolic()).astype(np.float64)
        return self._tensor_numeric
    
    def tensor_quimb(self, id : int, tags : dict = {}) -> qtn.Tensor:
        '''
        Return the Wigner 4j-symbol tensor as a quimb Tensor object.
        The tensor has indices [k_id, m1_id, m2_id, m3_id, m4_id], i.e. the
        names f"k_{id}", f"m1_{id}", ..., f"m4_{id}".

        Args:
            id (int): Identifier for the tensor indices (any value formatted
                into the index names; `SpinNetwork` passes str(node)).
            tags (dict): Optional tags for the tensor, passed to qtn.Tensor
                (a str or an iterable of str also works). Default {}: no tags.

        Returns:
            qtn.Tensor: Wigner 4j-symbol tensor as a quimb Tensor object, with
                the real float64 data of `tensor_numeric()`.

        Caveats:
            - Index names (`k_0`, `m1_0`) differ from the `network` convention
              (`k0`, `m0_1`), so these tensors do not plug into `network` functions.
        '''
        return qtn.Tensor(
            data=self.tensor_numeric(),
            inds=[f"k_{id}",f"m1_{id}",f"m2_{id}",f"m3_{id}",f"m4_{id}"],
            tags=tags,
        )

def wigner_element(j : int | Integer | Rational, m : int | Integer | Rational, mp : int | Integer | Rational, a : Expr, b : Expr) -> Expr:
    '''
    Compute the Wigner D-matrix element D_{m}^{m'}(h) for given spin j, magnetic numbers m, m', and SU(2) group element h represented by parameters a, b.
    h = [[a, -conjugate(b)], [b, conjugate(a)]], with |a|^2 + |b|^2 = 1.

    Args:
        j (int or Rational): Spin value (integer or half-integer).
        m (int or Rational): Magnetic number m.
        mp (int or Rational): Magnetic number m'.
        a (Expr): Parameter a of SU(2) group element, use sympy Expr.
        b (Expr): Parameter b of SU(2) group element, use sympy Expr.

    Returns:
        Expr: Wigner D-matrix element D^j_{m',m}(h), a sympy expression
            polynomial in a, b and their conjugates. For j = 1/2 the elements
            (rows m', columns m, ascending) form [[conj(a), -conj(b)], [b, a]].

    Raises:
        ValueError: If m or m' are not in range of spin j, or (from
            spins_range) if j is not an integer or half-integer.

    Caveats:
        - |a|^2 + |b|^2 = 1 is not checked; non-unitary (a, b) give a
          non-unitary "D-matrix" silently.
    '''
    if m not in spins_range(j):
        raise ValueError(f"Magnetic number m={m} is not in range of spin j={j}.")
    if mp not in spins_range(j):
        raise ValueError(f"Magnetic number m'={mp} is not in range of spin j={j}.")
    # k range ensuring nonnegative factorial arguments:
    # k >= 0, k >= m' - m, k <= j + m', k <= j - m
    kmin = max(0, int(mp - m))
    kmax = min(int(j + mp), int(j - m))

    if kmin > kmax:
        return 0

    # sqrt factor depends only on m, m'
    num = (factorial(j + mp) * factorial(j - mp) *
            factorial(j + m) * factorial(j - m))
    prefactor_sqrt = sqrt(num)

    s = 0
    for k in range(kmin, kmax + 1):
        den = (factorial(j + mp - k) *
                factorial(m - mp + k) *
                factorial(k) *
                factorial(j - m - k))

        coeff = prefactor_sqrt / den

        term = (coeff *
                a**(j + mp - k) *
                (-conjugate(b))**(m - mp + k) *
                b**k *
                conjugate(a)**(j - m - k))

        s += term

    return s

class WignerMatrix:
    '''
    Class representing the Wigner D-matrix D_{m}^{m'}(h) for given spin j and SU(2) group element h.
    Constructor arguments are documented in `__init__`.
    '''
    def __init__(self, j : int | Integer | Rational, a : Expr, b : Expr) -> None:
        '''
        Initialize the WignerMatrix for given spin j and SU(2) group element h represented by parameters a, b (sympy Expr).
        h = [[a, -conjugate(b)], [b, conjugate(a)]], with |a|^2 + |b|^2 = 1.
        The 2x2 matrix h is stored as `self.h`; the D-matrix is built lazily.

        Args:
            j (int or Rational): Spin value (integer or half-integer).
            a (Expr): Parameter a of SU(2) group element, use sympy Expr.
            b (Expr): Parameter b of SU(2) group element, use sympy Expr

        Caveats:
            - Neither j nor |a|^2 + |b|^2 = 1 is validated here; an invalid j
              raises only when `matrix()` is called.
        '''
        self.j = j
        self.a = a
        self.b = b
        self.h = Matrix([[a,-conjugate(b)],[b,conjugate(a)]])
        self._matrix = None

    def matrix(self) -> Matrix:
        '''
        Return the Wigner D-matrix as a sympy Matrix of shape (2j+1, 2j+1). If computed before, return cached version.

        Returns:
            Matrix: Wigner D-matrix (a mutable sympy Matrix), with entry
                [row, col] = D^j_{m',m}(h) for m' = spins_range(j)[row] and
                m = spins_range(j)[col] (ascending magnetic numbers); see
                wigner_element.

        Raises:
            ValueError: (from wigner_element / spins_range) if j is not an
                integer or half-integer.

        Caveats:
            - Rows/columns run over ascending m, so for j = 1/2 the matrix is
              [[conj(a), -conj(b)], [b, a]], not h itself.
        '''
        if self._matrix is None:
            self._matrix = zeros(2*self.j+1, 2*self.j+1)
            for i, m in enumerate(spins_range(self.j)):
                for j, mp in enumerate(spins_range(self.j)):
                    self._matrix[j,i] = wigner_element(self.j, m, mp, self.a, self.b)
        return self._matrix
    
class Holonomy:
    '''
    Class representing an SU(2) holonomy and its associated Wigner D-matrix tensor D_{mm'}(h).

    The link tensor is g D^j(h), with g the bilinear invariant form (see
    `_g_tensor`); for h = 1 it is the (unnormalised) link singlet of spin j.
    Constructor arguments are documented in `__init__`.

    Caveats:
        - For j = 1/2 this convention agrees with `network.holonomy_network`
          (link matrix singlet @ h.T) only up to a global gauge transformation:
          the same (a, b) does not give literally the same link matrix.
    '''
    def __init__(self, j : int | Integer | Rational, a : Expr, b : Expr) -> None:
        '''
        Initialize the Holonomy for given spin j and SU(2) group element h represented by parameters a, b (sympy Expr).
        h = [[a, -conjugate(b)], [b, conjugate(a)]], with |a|^2 + |b|^2 = 1.

        Args:
            j (int or Rational): Spin value (integer or half-integer).
            a (Expr): Parameter a of SU(2) group element, use sympy Expr.
            b (Expr): Parameter b of SU(2) group element, use sympy Expr.

        Caveats:
            - Nothing is validated here: neither j nor |a|^2 + |b|^2 = 1. j
              should equal the spin of the link the holonomy is put on.
        '''
        self.j = j
        self.a = a
        self.b = b
        self.wigner_matrix = None
        self.g = None

    def _g_tensor(self):
        '''
        Return the g tensor for given spin j as a sympy Matrix of shape (2j+1, 2j+1).
        g = (-1)^{j+m} delta_{m,-m'}

        Returns:
            Matrix: g tensor, entry [row, col] = g_{m', m} with m' = -m
                (rows and columns in ascending m order); for j = 1/2 it is
                [[0, -1], [1, 0]].
        '''
        tensor = zeros(2*self.j+1, 2*self.j+1)
        for i, m in enumerate(spins_range(self.j)):
            tensor[2*self.j-i,i] = (-1)**(self.j+m)    
        return tensor
    
    def tensor_symbolic(self) -> Matrix:
        '''
        Return the holonomy Wigner D-matrix tensor D_{mm'}(h) as a sympy Matrix of shape (2j+1, 2j+1).
        If computed before, return cached version (the factors g and D are
        cached; their product is formed on each call).

        Returns:
            Matrix: Holonomy Wigner D-matrix tensor, the product g * D^j(h)
                (exact sympy entries, ascending m). In a `SpinNetwork` its first
                index is attached at the edge's first node u, the second at v.
                Not normalised: for h = 1 and j = 1/2 it is [[0, -1], [1, 0]].
        '''
        if self.wigner_matrix is None:
            self.wigner_matrix = WignerMatrix(self.j, self.a, self.b).matrix()
        if self.g is None:
            self.g = self._g_tensor()
        return self.g * self.wigner_matrix

    def tensor_quimb(self, id : int, tags : dict ={}):
        '''
        Return the holonomy Wigner D-matrix tensor D_{mm'}(h) as a quimb Tensor object.
        The tensor has indices [m_id, mp_id], i.e. the names f"m_{id}" and
        f"mp_{id}".

        Args:
            id (int): Identifier for the tensor indices (any value formatted
                into the index names; `SpinNetwork` passes str(edge index)).
            tags (dict): Optional tags for the tensor, passed to qtn.Tensor
                (a str or an iterable of str also works). Default {}: no tags.

        Returns:
            qtn.Tensor: Holonomy Wigner D-matrix tensor as a quimb Tensor
                object: the numeric value of `tensor_symbolic()`, complex128 if any
                entry has a non-zero imaginary part, else real float64 (so real
                holonomies keep a real network).

        Caveats:
            - a and b must evaluate to numbers: free symbols make the
              conversion to complex128 fail.
        '''
        if self.wigner_matrix is None:
            self.wigner_matrix = WignerMatrix(self.j, self.a, self.b).matrix()
        if self.g is None:
            self.g = self._g_tensor()
        data = np.array((self.g*self.wigner_matrix).evalf(), dtype=np.complex128)
        if not np.any(data.imag):
            data = data.real        # real holonomies keep a real network
        return qtn.Tensor(
            data = data,
            inds = [f'm_{id}', f'mp_{id}'],
            tags = tags
        )
    
class SpinNetwork:
    '''
    Class representing a spin network and its associated tensor network state.

    Arbitrary spins and holonomies on a closed 4-valent graph; each node
    carries the Wigner 4j intertwiner of its slot spins, each link the
    holonomy tensor g D^j(h). Constructor arguments are documented in
    `__init__`.

    Caveats:
        - Needs sympy (`spinnet[engine]`); this module is not imported by
          `spinnet.__init__`, import it as `spinnet.engine`.
        - Spins and holonomies are attached in the INPUT edge order, not in
          `self.G.edges()` order; the slot wiring follows the input order too.
        - `.G` is an nx.Graph for simple input and an nx.MultiGraph when the
          input has parallel links or self-loops.
    '''
    def __init__(self, connectivty : list[tuple[int, int]], spins : list[int | Integer | Rational], holonomies : list[Holonomy]) -> None:
        '''
        Initialize the SpinNetwork with given connectivity, spins, and holonomies.

        `spins[i]` and `holonomies[i]` belong to the i-th edge `connectivty[i]`,
        and that edge's orientation (u, v) is kept: the holonomy tensor's first
        index is attached at u, its second at v. The legs of every node are
        filled in the order the edge list visits them (`edges_to_pairs`).

        Args:
            connectivty (list of tuple of int): List of edges representing the connectivity of the spin network.
                Parallel links (repeated pairs) and self-loops (u, u) are allowed;
                a self-loop occupies two legs of its node.
            spins (list of int or Rational): List of spins associated with each edge.
            holonomies (list of Holonomy): List of Holonomy objects associated with each edge.

        Raises:
            ValueError: if the three lists differ in length, a spin is not an
                int / sympy Integer / Rational, or a holonomy is not a Holonomy.

        Caveats:
            - Nodes must be labelled 0..N-1 and be 4-valent (a self-loop counts
              twice); this is not checked here, violations fail later.
            - Each holonomy's j must equal its edge's spin; not checked.
            - Half-integer spins must be sympy Rationals (`S(1)/2`); floats raise.
        '''
        if len(connectivty) != len(spins) or len(connectivty) != len(holonomies):
            raise ValueError("Length of connectivty, spins, and holonomies must be the same.")
        elif any(not isinstance(s, (int, Integer, Rational)) for s in spins):
            raise ValueError("All spins must be int or SymPy Integer or Rational (for half-integers).")
        elif any(not isinstance(h, Holonomy) for h in holonomies):
            raise ValueError("All holonomies must be instances of Holonomy class.")
        self.connectivty = [tuple(e) for e in connectivty]
        self.spins = list(spins)
        self.holonomies = list(holonomies)
        # self.G: an nx.Graph for a simple network (G[u][v]['spin'], as
        # before), an nx.MultiGraph if there are parallel links or self-loops
        # (then G[u][v][key]['spin'], keys 0, 1, ... in input order). Either
        # way the link order of the network is the INPUT order (`_pairs`),
        # never the graph's own iteration order.
        canon = [tuple(sorted(e)) for e in self.connectivty]
        simple = len(set(canon)) == len(canon) and all(u != v for u, v in canon)
        self.G = nx.Graph() if simple else nx.MultiGraph()
        self.G.add_nodes_from(sorted({x for e in self.connectivty for x in e}))
        for (u, v), spin, h in zip(self.connectivty, self.spins, self.holonomies):
            self.G.add_edge(u, v, spin=spin, h=h)
        self._tensor_network = None
        self._tensor_network_contracted_symbolic = None
        self._state_quimb = None
        self._state_vector = None

    def _pairs(self) -> list[tuple[int, int]]:
        '''
        Leg-index pair of every edge, in input order (`edges_to_pairs`).

        Returns:
            list[tuple[int, int]]: one (leg at u, leg at v) pair per input edge
                (u, v), with leg index = 4*node + slot.
        '''
        return edges_to_pairs(self.connectivty, N=self.G.number_of_nodes())

    def _slot_spins(self) -> list[list]:
        '''
        Spins on the four legs of every node, in SLOT order: the order in which
        `edges_to_pairs` assigns slots, i.e. the order the input edge list
        visits the node. The Wigner 4j tensor of node v must be built with its
        spins in this order, or its legs would not match the links joined to them.

        Returns:
            list[list]: `slots[v]` = spins on the legs of node v in slot order
                (four for a 4-valent node; a self-loop contributes its spin twice).
        '''
        slots = [[] for _ in range(self.G.number_of_nodes())]
        for (u, v), spin in zip(self.connectivty, self.spins):
            slots[u].append(spin)
            slots[v].append(spin)
        return slots

    def draw(self) -> None:
        '''
        Draw the spin network using NetworkX.

        Draws on the current matplotlib axes with a spring layout; each node
        pair is labelled with the spins of all its parallel links, and each
        self-loop with "loop <spins>" next to its node. Nothing is shown or
        saved (call plt.show() / plt.savefig()).
        '''
        import matplotlib.pyplot as plt

        pos = nx.spring_layout(self.G)
        nx.draw(self.G, pos, with_labels=True)
        # one label per node pair, listing the spins of all its parallel links;
        # self-loops are labelled next to their node
        labels: dict = {}
        for (u, v), spin in zip(self.connectivty, self.spins):
            key = (min(u, v), max(u, v))
            labels[key] = labels.get(key, []) + [str(spin)]
        simple = nx.Graph(self.G)
        simple.remove_edges_from(nx.selfloop_edges(simple))
        nx.draw_networkx_edge_labels(
            simple, pos, edge_labels={k: ",".join(l) for k, l in labels.items() if k[0] != k[1]})
        for (v, _), l in ((k, l) for k, l in labels.items() if k[0] == k[1]):
            plt.annotate("loop " + ",".join(l), pos[v], textcoords="offset points",
                         xytext=(0, 12), ha="center", fontsize=8)

    def tensor_network(self) -> qtn.TensorNetwork:
        '''
        Construct and return the tensor network representation of the spin network state using quimb.
        Order of links at nodes is determined by the order used in edges_to_pairs function.
        If already constructed, return the cached version.

        Returns:
            qtn.TensorNetwork: Tensor network representation of the spin network state:
                one Wigner 4j tensor per node (spins in slot order) and one
                holonomy tensor per link, joined by shared bond indices. The open
                indices are k_0 .. k_{N-1}, of dimension num_k of each node.
                Unnormalised; real unless some holonomy tensor is complex.

        Caveats:
            - Index names follow the engine convention (`k_0`), not the
              `network` one (`k0`), so `network.partial_trace` etc. do not apply.
            - The cached network object itself is returned; modifying it in
              place changes later results of `state_quimb` / `state_vector`.
        '''
        if self._tensor_network is None:
            pairs = self._pairs()
            N = self.G.number_of_nodes()
            slot_spins = self._slot_spins()
            iotas = [Wigner4j(*slot_spins[i]).tensor_quimb(id=str(i))
                     for i in range(N)]
            ghs = [holonomy.tensor_quimb(id=str(i)) for i, holonomy in enumerate(self.holonomies)]
            for i,(p,q) in enumerate(pairs):
                qtn.connect(iotas[p//4], ghs[i],p%4+1,0)
                qtn.connect(iotas[q//4], ghs[i],q%4+1,1)
            self._tensor_network = qtn.TensorNetwork(iotas+ghs)
        return self._tensor_network
    
    def tensor_network_contracted_symbolic(self):
        """
        Contract the tensor network to obtain the spin network state as a symbolic
        sympy Array (contracted as a numpy object-ndarray, see contract_network).
        The result has one k-index per node (in node order
        0 … N-1), where each k-index runs over the allowed intermediate spins of
        that node. If computed before, return the cached version.

        Returns:
            sympy Array of shape (num_k_0, num_k_1, ..., num_k_{N-1}): exact
                amplitudes, divided by sqrt(sum of squared amplitudes).

        Raises:
            ValueError: (from contract_network) if a holonomy's dimension does
                not match its link's spin, or a pairwise step needs more than
                52 labels.

        Caveats:
            - The norm is sqrt(sum R_i^2) WITHOUT complex conjugation: the result
              is unit-norm only for real amplitudes (real holonomies).
            - Exact symbolic contraction: cost grows fast with spins and N.
        """
        if self._tensor_network_contracted_symbolic is not None:
            return self._tensor_network_contracted_symbolic

        N = self.G.number_of_nodes()

        # One Wigner4j tensor per node, legs in slot order (edges_to_pairs)
        slot_spins = self._slot_spins()
        T_list = [
            np.asarray(
                Wigner4j(*slot_spins[i]).tensor_symbolic().tolist(),
                dtype=object
            )
            for i in range(N)
        ]

        # One holonomy matrix per edge, in input order -- the order of pairs
        H_list = [
            np.asarray(h.tensor_symbolic().tolist(), dtype=object)
            for h in self.holonomies
        ]

        pairs = self._pairs()

        R = contract_network(T_list, pairs, H=H_list)
        R = Array(R.tolist())
        norm = sqrt(np.dot(flatten(R),flatten(R)))
        R = R / norm
        self._tensor_network_contracted_symbolic = R
        return self._tensor_network_contracted_symbolic
                    
    
    def state_quimb(self, normalize : bool =True) -> qtn.Tensor:
        '''
        Contract the tensor network to obtain the spin network state as a quimb Tensor object.
        If already computed, return the cached version.

        Args:
            normalize (bool): Whether to normalize the state. Default is True.

        Returns:
            qtn.Tensor: Spin network state as a quimb Tensor object, with open
                indices k_0 .. k_{N-1}; float64 or complex128 (complex if some
                holonomy tensor is).

        Caveats:
            - The cache ignores `normalize`: whatever the first call produced is
              returned by every later call.
            - N is taken as num_tensors // 3, which assumes a closed 4-valent
              network (N node tensors + 2N link tensors).
        '''
        if self._state_quimb is None:
            if self._tensor_network is None:
                self.tensor_network()
            N = self._tensor_network.num_tensors//3
            state = self._tensor_network.contract(optimize='auto-hq')
            
            if normalize:
                nodes=('k_'+str(i) for i in range(N))
                state_tensor = state.to_dense(nodes)
                dot = (state_tensor.conj() * state_tensor).sum()
                norm = np.sqrt(np.real(dot))
                state = state / norm
            self._state_quimb = state
        return self._state_quimb
    
    def state_vector(self, normalize : bool =True) -> np.ndarray:
        '''
        Return the spin network state as a dense numpy array (state vector).
        If already computed, return the cached version.

        Args:
            normalize (bool): Whether to normalize the state. Default is True.

        Returns:
            np.ndarray: Spin network state as a dense numpy array: 1-D, length
                num_k_0 * ... * num_k_{N-1}, the k-indices fused with node 0 most
                significant; float64 or complex128.

        Caveats:
            - `normalize=False` does not give the raw state: it calls
              `state_quimb()` with its default normalize=True unless that was
              already cached. The cache also ignores `normalize` on later calls.
        '''
        if self._state_vector is None:
            if self._state_quimb is None:
                self.state_quimb()
            N = self._tensor_network.num_tensors//3
            nodes=('k_'+str(i) for i in range(N))
            state = self._state_quimb.to_dense(nodes)
            if normalize:
                dot = (state.conj() * state).sum()
                norm = np.sqrt(np.real(dot))
                state = state / norm
            self._state_vector = state
        return self._state_vector