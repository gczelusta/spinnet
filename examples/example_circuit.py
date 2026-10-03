"""
Compile spin networks into quantum circuits.

Run:  python examples/example_circuit.py     (needs the [circuits] extra)
"""

import networkx as nx
import numpy as np

import spinnet_mi as sm

# --- the pentagram: K5 compiles to 12 qubits, one block per node -----------
G = nx.complete_graph(5)
spec = sm.build_circuit(G)
print("pentagram (K5):", spec["n_wires"], "qubits |",
      "".join(spec["types"][v] for v in spec["order"]),
      "| k:", spec["res"], "| projected:", sorted(spec["proj"]))
_, p = sm.projected_state(spec)
print(f"postselection probability = {p:.6f}")

# The compiled state is the state the tensor network contracts, up to the leg
# relabelling the blocks force -- i.e. up to local unitaries, so the MI agrees
# exactly. `spec["pairs"]` is the circuit's own leg pairing.
psi = sm.circuit_state(G).ravel()
net = sm.get_network([sm.singlet()] * G.number_of_edges(), spec["pairs"],
                     sm.get_iota(), N=5)
ref = np.asarray(sm.contract_state(net).transpose(
    *[f"k{i}" for i in range(5)]).data).ravel()
ref /= np.linalg.norm(ref)
print(f"fidelity(circuit, network from spec['pairs']) = {abs(np.vdot(psi, ref)):.15f}")
print("edge MI (all edges equal):",
      f"{np.mean(list(sm.mi_from_graph(G).values())):.6f}\n")

# --- ordering trade-off on a larger graph ---------------------------------
G = nx.random_regular_graph(4, 24, seed=24)
n = G.number_of_nodes()
print(f"random 4-regular graph, n={n}, floor 2n+2 = {2 * n + 2}\n")
print(f"{'strategy':22} {'qubits':>7} {'proj':>6} {'depth':>6} "
      f"{'1q':>5} {'2q':>5} {'shots':>7}")
for name, order in (("min width", sm.min_width_order(G, seed=24)),
                    ("trade-off lam=0.3", sm.pareto_order(G, 0.3, seed=3)),
                    ("min depth", sm.min_depth_order(G))):
    m = sm.metrics(G, order)
    print(f"{name:22} {m['qubits']:>7} {m['projections']:>6} "
          f"{sm.circuit_depth(G, order):>6} {m['one_qubit_gates']:>5} "
          f"{m['two_qubit_gates']:>5} {m['relative_shots']:>6}x")
