"""
Elementary tensors of the flat $j=1/2$ sector: the 4-valent intertwiner `iota`
and the SU(2) singlet carried by every link.
"""

from importlib.resources import files

import numpy as np

_iota = None


def get_iota() -> np.ndarray:
    r'''
    Return the 4-valent $j=1/2$ intertwiner tensor `iota`, shape `(2, 2, 2, 2, 2)`:
    axis 0 is the intertwiner (qubit) index $k\in\{0, 1\}$, axes 1..4 are the four
    leg magnetic indices. The two k-components are orthonormal.

    Loaded lazily from the bundled data file and cached. If the data file is
    missing (e.g. a source checkout without package data), `iota` is
    reconstructed from `spinnet.engine.Wigner4j`, which requires sympy.

    Returns:
        np.ndarray: the real `(2, 2, 2, 2, 2)` intertwiner, axis 0 = qubit index
            $k$, axes 1..4 = leg slots 0..3. The same cached array is returned on
            every call.

    Raises:
        ImportError: if the data file is missing and sympy (the `engine` extra)
            is not installed.

    Caveats:
        - The returned array is the module-level cache, not a copy: modifying
          it in place changes every network built afterwards.
        - The fallback emits a UserWarning; its qubit basis may differ from the
          bundled one by a local unitary, which leaves MI and entropies unchanged
          but not basis-dependent quantities (state vectors, RDM entries).
    '''
    global _iota
    if _iota is not None:
        return _iota
    try:
        with files("spinnet.data").joinpath("iota_spin_12.npy").open("rb") as f:
            _iota = np.load(f, allow_pickle=False)
    except FileNotFoundError:
        import warnings

        from sympy import Rational

        from .engine import Wigner4j

        # Wigner 4j tensor for j1 = ... = j4 = 1/2; shape (num_k=2, 2, 2, 2, 2).
        # Its k-components are already orthonormal (3j-symbol orthogonality), so
        # this is a valid intertwiner/qubit basis. Any residual basis choice is a
        # local unitary on the node, under which the MI is invariant.
        _iota = Wigner4j(*([Rational(1, 2)] * 4)).tensor_numeric()
        warnings.warn(
            "bundled iota_spin_12.npy not found; reconstructed iota from "
            "spinnet.engine.Wigner4j. Verify it matches the precomputed "
            "convention before trusting numbers."
        )
    return _iota


def singlet() -> np.ndarray:
    r'''
    The normalised SU(2) singlet carried by every link of the flat state,
    as a `(2, 2)` matrix: $(|01\rangle - |10\rangle)/\sqrt{2}$.

    Returns:
        np.ndarray: real `(2, 2)` array `[[0, 1], [-1, 0]] / sqrt(2)`; row = leg at
            the first end of the link, column = leg at the second end. A new
            array on every call.

    Caveats:
        - The singlet is antisymmetric: swapping the two ends of a link flips
          its sign (and the sign of the state).
    '''
    return np.array([[0.0, 1.0], [-1.0, 0.0]]) / np.sqrt(2.0)
