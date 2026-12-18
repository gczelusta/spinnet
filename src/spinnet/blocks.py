r"""
PennyLane gate blocks for compiling a spin network into a circuit.

One block per node, selected by the node's in-degree $d$ in a topological
order of the graph ($d = 0,\dots,4$ gives blocks A to E). A block prepares the
node's 4-valent $j=1/2$ intertwiner and entangles it with the wires of the
links already present, consuming $d$ incoming link wires and creating `NEW_QUBITS[d]` fresh ones; the
wires of the incoming links other than the node's own k wire are afterwards
postselected on $|0\rangle$ (see `spinnet.circuits`).

Every block acts on the same 5-wire layout in the A/B case and 4 wires in the
C/D/E case; the wire order expected by each `circX(wires=...)` is fixed by
`circuits.LAYOUT`, which was recovered numerically by matching each block's
tensor against block A's.

Importing this module requires PennyLane (`pip install "spinnet[circuits]"`);
nothing else in the package imports it at module level.
"""

import numpy as np
import pennylane as qml

__all__ = ["circA", "circB", "circC", "circD", "circE", "circAA", "circBB",
           "BLOCKS"]

# 2*arccos(1/sqrt(3)): the angle that dials in the 1:2 amplitude ratio of the
# 4-valent j=1/2 intertwiner basis.
_THETA = 2 * np.arccos(1 / np.sqrt(3))


def _tail(wires):
    r"""
    Shared tail of blocks C, D and E: the intertwiner rotation on wires 0,1.

    Queues $T$, $T^\dagger$, Hadamard, CNOT, $\mathrm{CRY}(-\theta)$ and Pauli-$X$ gates on
    `wires[0]` and `wires[1]` only.

    Args:
        wires (sequence): the calling block's wires; only `wires[0]` and
            `wires[1]` are touched.
    """
    qml.adjoint(qml.T)(wires=wires[0])
    qml.T(wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.Hadamard(wires=wires[0])
    qml.T(wires=wires[0])
    qml.CNOT(wires=[wires[1], wires[0]])

    qml.adjoint(qml.T)(wires=wires[0])
    qml.T(wires=wires[1])
    qml.Hadamard(wires=wires[0])
    qml.CNOT(wires=[wires[0], wires[1]])

    qml.PauliX(wires=wires[1])
    qml.CRY(-_THETA, wires=[wires[1], wires[0]])
    qml.PauliX(wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.PauliX(wires=wires[0])


def _fresh_intertwiner(wires):
    r"""
    Shared head of blocks A and B: prepare the intertwiner on wires 0,2,3,4.

    Queues the RY/CNOT/CRY/Pauli gates that put `wires[0]` (the k qubit) and
    `wires[2]`, `wires[3]`, `wires[4]` in the intertwiner state; `wires[1]`
    is untouched.

    Args:
        wires (sequence): the calling block's 5 wires.

    Caveats:
        - Assumes wires 0, 2, 3, 4 start in $|0\rangle$.
    """
    qml.RY(_THETA, wires=wires[2])
    qml.RY(np.pi / 4, wires=wires[3])
    qml.CNOT(wires=[wires[2], wires[3]])
    qml.RY(-np.pi / 4, wires=wires[3])
    qml.CNOT(wires=[wires[3], wires[4]])
    qml.CNOT(wires=[wires[2], wires[3]])

    qml.CRY(-np.pi / 3, wires=[wires[3], wires[0]])
    qml.PauliX(wires=wires[3])

    qml.CRY(np.pi / 3, wires=[wires[4], wires[0]])

    qml.PauliZ(wires=wires[4])
    qml.PauliX(wires=wires[4])

    qml.CNOT(wires=[wires[2], wires[0]])
    qml.PauliX(wires=wires[0])


def circA(wires):
    r"""
    In-degree 0: fresh node, 5 new qubits, nothing projected.

    Prepares the node's intertwiner and its four outgoing link halves on 5
    fresh wires.

    Args:
        wires (sequence): 5 wires in `circuits.LAYOUT[0]` order: `wires[0]`
            the k qubit, `wires[1..4]` the outgoing links of slots 0, 1, 2, 3.

    Caveats:
        - All 5 wires must start in $|0\rangle$; the block queues PennyLane gates and
          must be called inside a QNode or tape.
    """
    _fresh_intertwiner(wires)

    qml.Hadamard(wires=wires[1])
    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])


def circB(wires):
    r"""
    In-degree 1: consumes one incoming link wire, 4 new qubits.

    Args:
        wires (sequence): 5 wires in `circuits.LAYOUT[1]` order: `wires[0]`
            the fresh k qubit, `wires[1]` the incoming link (slot 1),
            `wires[2]`, `wires[3]`, `wires[4]` the outgoing links of slots
            0, 3, 2.

    Caveats:
        - The slot pattern is interleaved (outgoing slots 0, 3, 2); like every
          block's fixed pattern it is moved to requested slots by
          `build_circuit(..., pairs=...)`.
        - `wires[1]` must be postselected on $|0\rangle$ afterwards.
    """
    qml.RY(-np.pi, wires=wires[1])

    _fresh_intertwiner(wires)

    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])
    qml.Hadamard(wires=wires[1])


def circC(wires):
    r"""
    In-degree 2: consumes two incoming link wires, 2 new qubits.

    Args:
        wires (sequence): 4 wires in `circuits.LAYOUT[2]` order: `wires[0]`,
            `wires[1]` the incoming links of slots 2, 3, and `wires[2]`,
            `wires[3]` the fresh outgoing links of slots 0, 1.

    Caveats:
        - The incoming wire `wires[0]` becomes the node's k qubit; only
          `wires[1]` is postselected on $|0\rangle$.
    """
    qml.RY(-np.pi, wires=wires[0])
    qml.RY(-np.pi, wires=wires[1])

    qml.CNOT(wires=[wires[0], wires[1]])
    qml.Hadamard(wires=wires[0])

    qml.CNOT(wires=[wires[0], wires[2]])
    qml.Hadamard(wires=wires[2])
    qml.CNOT(wires=[wires[2], wires[3]])

    qml.CNOT(wires=[wires[1], wires[3]])

    _tail(wires)


def circD(wires):
    r"""
    In-degree 3: consumes three incoming link wires, 1 new qubit.

    Args:
        wires (sequence): 4 wires in `circuits.LAYOUT[3]` order: `wires[0..2]`
            the incoming links of slots 3, 2, 1, and `wires[3]` the fresh
            outgoing link of slot 0.

    Caveats:
        - The incoming slots are reversed (3, 2, 1); like every block's fixed
          pattern it is moved to requested slots by
          `build_circuit(..., pairs=...)`.
        - `wires[0]` becomes the k qubit; `wires[1]`, `wires[2]` must be
          postselected on $|0\rangle$.
    """
    qml.RY(-np.pi, wires=wires[0])
    qml.RY(-np.pi, wires=wires[1])
    qml.RY(-np.pi, wires=wires[2])

    qml.CNOT(wires=[wires[0], wires[1]])
    qml.CNOT(wires=[wires[2], wires[3]])
    qml.Hadamard(wires=wires[0])
    qml.Hadamard(wires=wires[2])

    qml.CNOT(wires=[wires[0], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])

    _tail(wires)


def circE(wires):
    r"""
    In-degree 4: closes the node, no new qubits.

    Args:
        wires (sequence): 4 wires in `circuits.LAYOUT[4]` order: the incoming
            links of slots 0, 1, 2, 3.

    Caveats:
        - `wires[0]` becomes the k qubit; `wires[1..3]` must be postselected
          on $|0\rangle$.
    """
    qml.RY(-np.pi, wires=wires[0])
    qml.RY(-np.pi, wires=wires[1])
    qml.RY(-np.pi, wires=wires[2])
    qml.RY(-np.pi, wires=wires[3])

    qml.CNOT(wires=[wires[0], wires[1]])
    qml.CNOT(wires=[wires[2], wires[3]])
    qml.Hadamard(wires=wires[0])
    qml.Hadamard(wires=wires[2])

    qml.CNOT(wires=[wires[0], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])

    _tail(wires)


def _fresh_intertwiner_alt(wires):
    """
    Head of the AA/BB variants: the `wires[0]` controls act before the flips.

    Same gates as `_fresh_intertwiner` but with the Pauli-$X$ flips queued
    before the CNOT/CRY gates targeting `wires[0]`; touches wires 0, 2, 3, 4.

    Args:
        wires (sequence): the calling block's 5 wires.
    """
    qml.RY(_THETA, wires=wires[2])
    qml.RY(np.pi / 4, wires=wires[3])
    qml.CNOT(wires=[wires[2], wires[3]])
    qml.RY(-np.pi / 4, wires=wires[3])
    qml.CNOT(wires=[wires[3], wires[4]])
    qml.CNOT(wires=[wires[2], wires[3]])

    qml.PauliX(wires=wires[3])

    qml.PauliZ(wires=wires[4])
    qml.PauliX(wires=wires[4])

    qml.PauliX(wires=wires[0])
    qml.CNOT(wires=[wires[2], wires[0]])
    qml.CRY(np.pi / 3, wires=[wires[4], wires[0]])
    qml.CRY(-np.pi / 3, wires=[wires[3], wires[0]])


def circAA(wires):
    """Variant of `circA` with the flips applied before the controlled gates.

    Not equivalent to `circA` (the $X$ gates change what the CRYs control on) and
    not used by `spinnet.circuits`; kept from the original block definitions.

    Args:
        wires (sequence): 5 wires, indexed as in `circA`.

    Caveats:
        - Not in `BLOCKS` and not covered by `circuits.LAYOUT` or the cost
          tables; do not substitute it for `circA` in `build_circuit`.
    """
    _fresh_intertwiner_alt(wires)

    qml.Hadamard(wires=wires[1])
    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])


def circBB(wires):
    """
    Variant of `circB`; see `circAA`.

    Args:
        wires (sequence): 5 wires, indexed as in `circB`.

    Caveats:
        - Not equivalent to `circB`, not in `BLOCKS` and not covered by
          `circuits.LAYOUT`; do not substitute it in `build_circuit`.
    """
    qml.RY(-np.pi, wires=wires[1])

    _fresh_intertwiner_alt(wires)

    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])
    qml.Hadamard(wires=wires[1])


#: Block for each in-degree, i.e. the default `blocks` mapping of `build_circuit`.
BLOCKS = {"A": circA, "B": circB, "C": circC, "D": circD, "E": circE}
