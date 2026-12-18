"""
Compile spin networks into quantum circuits.

Run:  python examples/example_circuit.py     (needs the [circuits] extra)
"""

import networkx as nx
import numpy as np

import spinnet as sn

# --- the pentagram: K5 compiles to 12 qubits, one block per node -----------
G = nx.complete_graph(5)
spec = sn.build_circuit(G)
print("pentagram (K5):", spec["n_wires"], "qubits |",
      "".join(spec["types"][v] for v in spec["order"]),
      "| k:", spec["res"], "| projected:", sorted(spec["proj"]))
_, p = sn.projected_state(spec)
print(f"postselection probability = {p:.6f}")

# The compiled state is the state the tensor network contracts, in the
# intertwiner basis fixed by the slots the blocks force -- i.e. up to local
# unitaries, so the MI agrees exactly. `spec["pairs"]` is the circuit's own leg
# pairing; build_circuit(G, pairs=...) moves the legs to any other slots.
psi = sn.circuit_state(G).ravel()
net = sn.get_network([sn.singlet()] * G.number_of_edges(), spec["pairs"],
                     sn.get_iota(), N=5)
ref = np.asarray(sn.contract_state(net).transpose(
    *[f"k{i}" for i in range(5)]).data).ravel()
ref /= np.linalg.norm(ref)
print(f"fidelity(circuit, network from spec['pairs']) = {abs(np.vdot(psi, ref)):.15f}")
flat = np.asarray(sn.contract_state(sn.flat_network(G)).transpose(
    *[f"k{i}" for i in range(5)]).data).ravel()
flat /= np.linalg.norm(flat)
psi_el = sn.circuit_state(G, pairs=sn.edges_to_pairs(G.edges())).ravel()
print(f"fidelity(circuit, flat_network): {abs(np.vdot(psi, flat)):.6f} with the "
      f"compiler's slots, {abs(np.vdot(psi_el, flat)):.15f} with pairs=edge list")
print("edge MI (all edges equal):",
      f"{np.mean(list(sn.mi_from_graph(G).values())):.6f}\n")

# --- ordering trade-off on a larger graph ---------------------------------
G = nx.random_regular_graph(4, 24, seed=24)
n = G.number_of_nodes()
print(f"random 4-regular graph, n={n}, floor 2n+2 = {2 * n + 2}\n")
print(f"{'strategy':22} {'qubits':>7} {'proj':>6} {'depth':>6} "
      f"{'1q':>5} {'2q':>5} {'shots':>7}")
for name, order in (("min width", sn.min_width_order(G, seed=24)),
                    ("trade-off lam=0.3", sn.pareto_order(G, 0.3, seed=3)),
                    ("min depth", sn.min_depth_order(G))):
    m = sn.metrics(G, order)
    print(f"{name:22} {m['qubits']:>7} {m['projections']:>6} "
          f"{sn.circuit_depth(G, order):>6} {m['one_qubit_gates']:>5} "
          f"{m['two_qubit_gates']:>5} {m['relative_shots']:>6}x")
