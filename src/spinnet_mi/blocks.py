"""
PennyLane gate blocks for compiling a spin network into a circuit.

One block per node, selected by the node's in-degree d in a topological order
of the graph (0..4 -> blocks A..E). A block prepares the node's 4-valent j=1/2
intertwiner and entangles it with the wires of the links already present,
consuming d incoming link wires and creating `NEW_QUBITS[d]` fresh ones; the
wires of the incoming links other than the node's own k wire are afterwards
postselected on |0> (see `spinnet_mi.circuits`).

Every block acts on the same 5-wire layout in the A/B case and 4 wires in the
C/D/E case; the wire order expected by each `circX(wires=...)` is fixed by
`circuits.LAYOUT`, which was recovered numerically by matching each block's
tensor against block A's.

Importing this module requires PennyLane (`pip install "spinnet-mi[circuits]"`);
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
    """Shared tail of blocks C, D and E: the intertwiner rotation on wires 0,1."""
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
    """Shared head of blocks A and B: prepare the intertwiner on wires 0,2,3,4."""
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
    """In-degree 0: fresh node, 5 new qubits, nothing projected."""
    _fresh_intertwiner(wires)

    qml.Hadamard(wires=wires[1])
    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])


def circB(wires):
    """In-degree 1: consumes one incoming link wire, 4 new qubits."""
    qml.RY(-np.pi, wires=wires[1])

    _fresh_intertwiner(wires)

    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])
    qml.Hadamard(wires=wires[1])


def circC(wires):
    """In-degree 2: consumes two incoming link wires, 2 new qubits."""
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
    """In-degree 3: consumes three incoming link wires, 1 new qubit."""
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
    """In-degree 4: closes the node, no new qubits."""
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
    """Head of the AA/BB variants: the wires[0] controls act before the flips."""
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

    Not equivalent to `circA` (the X gates change what the CRYs control on) and
    not used by `spinnet_mi.circuits`; kept from the original block definitions.
    """
    _fresh_intertwiner_alt(wires)

    qml.Hadamard(wires=wires[1])
    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])


def circBB(wires):
    """Variant of `circB`; see `circAA`."""
    qml.RY(-np.pi, wires=wires[1])

    _fresh_intertwiner_alt(wires)

    qml.CNOT(wires=[wires[1], wires[2]])
    qml.CNOT(wires=[wires[1], wires[3]])
    qml.CNOT(wires=[wires[1], wires[4]])
    qml.Hadamard(wires=wires[1])


#: Block for each in-degree, i.e. the default `blocks` mapping of `build_circuit`.
BLOCKS = {"A": circA, "B": circB, "C": circC, "D": circD, "E": circE}
