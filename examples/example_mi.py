"""
Minimal example: flat j=1/2 spin-network state on K5, intertwiner MI two ways
(plain scan vs symmetry-reduced), agreement check.

Run from the package root:  python examples/example_mi.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import networkx as nx
import numpy as np

import spinnet_mi as sm


def canon(mis: dict) -> dict:
    return {tuple(sorted(k)): v for k, v in mis.items()}


def main() -> None:
    G = nx.complete_graph(5)  # the unique 4-regular graph on N=5
    print(f"Graph: N={G.number_of_nodes()}, edges={G.number_of_edges()}")
    print(f"vertex-transitive: {sm.is_vertex_transitive(G)}, "
          f"edge-transitive: {sm.is_edge_transitive(G)}")

    mi_plain = canon(sm.mi_from_graph(G))
    mi_sym = canon(sm.mi_from_graph_symmetric(G))

    print("\nEdge MI (plain scan):")
    for e, v in sorted(mi_plain.items()):
        print(f"  {e}: {v:.6f}")

    diff = max(abs(mi_plain[k] - mi_sym[k]) for k in mi_plain)
    print(f"\nmax |plain - symmetric| = {diff:.3e}   (machine precision expected)")

    vals = list(mi_plain.values())
    print(f"MI over edges: mean={np.mean(vals):.6f} std={np.std(vals):.3e}")
    print("(std ~ 0 => uniform edge MI, as required for the edge-transitive K5)")


if __name__ == "__main__":
    main()
