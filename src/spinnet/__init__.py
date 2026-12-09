"""
spinnet: exact quantum-information and quantum-geometry structure of
spin-network states (intertwiner mutual information, entanglement, geometry).
Named graphs ($K_5$, $K_{4,4}$, Folkman, Doyle-Holt, wreaths, tori, ...) are in
`spinnet.graphs`.

Closed 4-valent graphs with all links in the fundamental $j=1/2$ representation.
The flat state (trivial holonomy) is built by `flat_network` and used by the
`*_from_graph` wrappers; `holonomy_network` puts $SU(2)$ holonomies on the links, and
every function taking a network accepts it (the symmetry-reduced ones assume
the flat state and warn otherwise). Each node is a
qubit (2-dimensional intertwiner space); the package computes the gauge-
invariant intertwiner MI between nodes, exactly, by tensor-network contraction,
with an optional automorphism-orbit reduction that computes one reduced density
matrix per orbit. Graphs may be simple (`nx.Graph`) or multigraphs
(`nx.MultiGraph`) with parallel links and self-loops. The concurrence of node pairs
(entanglement of two intertwiner qubits) has the same API (`spinnet.entanglement`),
and so do the correlations of the geometry of the quantum tetrahedra -- dihedral
angles and (oriented) volume (`spinnet.geometry`).

Quick start:

    import networkx as nx
    import spinnet as sn

    G = sn.wreath(6)                          # W(6,2) = Ci12(1,5), 4-regular
    mi = sn.mi_from_graph_symmetric(G)        # edge MI, orbit-reduced
    mi_full = sn.mi_from_graph(G, full=True)  # all pairs, plain scan

The general engine for arbitrary spins (requires sympy) lives in
`spinnet.engine` and is not imported by default. `spinnet.circuits`
compiles the same states into quantum circuits; its gate blocks
(`spinnet.blocks`) need PennyLane and are imported only when used.
"""

from .circuits import (build_circuit, circuit_depth, circuit_state,
                       indegrees, metrics, min_depth_order, min_width_order,
                       pareto_order, projected_state)
from .entanglement import (concurrence, concurrence_from_graph,
                           concurrence_from_graph_symmetric, concurrence_from_rdms,
                           concurrence_from_rho, concurrence_structure,
                           concurrence_structure_symmetric, log_negativity,
                           log_negativity_from_rho, log_negativity_from_state,
                           region_structure, region_structure_from_graph,
                           concurrence_lower_bound_from_rho, i_concurrence,
                           i_concurrence_from_rho, i_concurrence_from_state,
                           pair_structure)
from .entropy import (entropy, entropy_from_rho, entropy_from_state,
                      mi_from_graph, mutual_info,
                      mutual_information_structure)
from .network import (adjacent_pairs, check_four_valent, contract_state,
                      edges_to_pairs, flat_network, holonomy_network, is_simple,
                      get_network, get_path_optimizer, get_state_tensor,
                      pairs_to_edges, partial_trace, reduce_rho,
                      rho_from_state)
from .rdms import (expect, load_rdms, mi_from_rdms, orbit_map,
                   rdm_structure, save_rdms)
from .symmetry import (is_edge_transitive, is_vertex_transitive,
                       mi_from_graph_symmetric,
                       mutual_information_structure_symmetric, pair_orbit_reps)
from .geometry import (correlation_matrix, cos_dihedral_operator, dihedral_correlation,
                       dihedral_correlation_from_rho, dot_operator, geometric_correlations_from_rho,
                       geometric_frame, geometric_structure, geometric_structure_from_graph,
                       link_slots, node_geometry, node_geometry_structure,
                       oriented_volume_correlation_from_rho, oriented_volume_operator,
                       spin_matrices, volume_operator)
from .graphs import (circulant, dipole, doyle_holt, folkman, graph_14_2, graph_names,
                     k44, k5, named_graph, octahedron, ring, standard_graphs, torus,
                     wreath)
from .tensors import get_iota, singlet
from .viz import (draw_mi_graph, draw_pair_structure, draw_region_structure, mi_to_json,
                  pair_stats,
                  pair_structure_to_json, stats_of_mi)

__version__ = "0.1.0"

__all__ = [
    "get_iota", "singlet",
    "edges_to_pairs", "pairs_to_edges", "get_network", "flat_network",
    "holonomy_network",
    "adjacent_pairs", "check_four_valent", "is_simple",
    "contract_state", "get_state_tensor", "partial_trace", "get_path_optimizer",
    "rho_from_state", "reduce_rho",
    "entropy", "entropy_from_rho", "entropy_from_state", "mutual_info",
    "mutual_information_structure", "mi_from_graph",
    "rdm_structure", "mi_from_rdms",
    "orbit_map", "expect", "save_rdms", "load_rdms",
    "is_vertex_transitive", "is_edge_transitive", "pair_orbit_reps",
    "mutual_information_structure_symmetric", "mi_from_graph_symmetric",
    "concurrence_from_rho", "concurrence", "pair_structure",
    "concurrence_structure", "concurrence_structure_symmetric",
    "concurrence_from_graph", "concurrence_from_graph_symmetric",
    "concurrence_from_rdms",
    "log_negativity", "log_negativity_from_rho", "log_negativity_from_state",
    "region_structure", "region_structure_from_graph",
    "concurrence_lower_bound_from_rho", "i_concurrence", "i_concurrence_from_rho",
    "i_concurrence_from_state",
    "draw_pair_structure", "draw_region_structure", "pair_stats", "pair_structure_to_json",
    "draw_mi_graph", "stats_of_mi", "mi_to_json",
    "build_circuit", "projected_state", "circuit_state", "circuit_depth",
    "metrics", "indegrees", "min_width_order", "min_depth_order",
    "pareto_order",
    "__version__",
    "spin_matrices", "dot_operator", "cos_dihedral_operator", "oriented_volume_operator",
    "volume_operator", "geometric_frame", "link_slots", "node_geometry",
    "correlation_matrix", "geometric_correlations_from_rho", "dihedral_correlation_from_rho",
    "oriented_volume_correlation_from_rho", "geometric_structure",
    "geometric_structure_from_graph", "dihedral_correlation", "node_geometry_structure",
    "k5", "octahedron", "k44", "wreath", "torus", "circulant", "ring", "folkman",
    "doyle_holt", "graph_14_2", "dipole", "named_graph", "graph_names", "standard_graphs",
]
