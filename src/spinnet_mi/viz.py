"""
Drawing and export helpers for pair structures: dicts {pair: value} such as
the mutual information or the concurrence of node pairs.
"""

import json
import warnings

import networkx as nx
import numpy as np

from .network import adjacent_pairs


def draw_pair_structure(G: nx.Graph, values: dict[tuple[int, int], float],
                        scale: float = 20, full: bool = False, pos=None) -> None:
    '''
    Draw the graph with edge widths proportional to a pair quantity: the
    mutual information (mi_from_graph, mutual_information_structure), the
    concurrence (concurrence_from_graph, concurrence_structure), or any other
    {pair: value} dict with the same keys (entanglement.pair_structure).

    Args:
        G (nx.Graph or nx.MultiGraph): graph to be drawn. Each pair of adjacent
            nodes is drawn once with its value (parallel links and self-loops of
            a multigraph are not drawn separately).
        values (dict[tuple[int, int], float]): pair structure, keys as returned
            by the *_structure functions (see network.adjacent_pairs).
        scale (float): scaling factor for edge widths.
        full (bool): if True draw all node pairs (values must be a full
            structure).
        pos (dict): optional networkx layout (node -> position).
    '''
    H = nx.Graph()
    H.add_nodes_from(range(G.number_of_nodes()))
    H.add_weighted_edges_from([(u, v, scale * values[(u, v)])
                               for u, v in adjacent_pairs(G, full=full)])
    widths = [H[u][v]['weight'] for u, v in H.edges()]
    if pos:
        nx.draw(H, with_labels=True, width=widths, pos=pos)
    else:
        nx.draw(H, with_labels=True, width=widths)


def draw_mi_graph(G: nx.Graph, mis: dict[tuple[int, int], float], scale: float = 20,
                  full: bool = False, pos=None) -> None:
    '''
    Deprecated alias of draw_pair_structure, kept for backward compatibility.
    '''
    warnings.warn("draw_mi_graph is deprecated; use draw_pair_structure, which draws "
                  "any pair quantity (MI, concurrence, ...)", DeprecationWarning,
                  stacklevel=2)
    draw_pair_structure(G, mis, scale=scale, full=full, pos=pos)


def pair_stats(values: dict[tuple[int, int], float]) -> str:
    '''
    Mean and standard deviation of the values of a pair structure (MI,
    concurrence, ...), formatted.
    '''
    v = list(values.values())
    return f'Mean: {np.mean(v):.2f} std: {np.std(v):.2f}'


def pair_structure_to_json(values: dict[tuple[int, int], float], N: int, gi: int,
                           full: bool = False, folder: str = ".",
                           quantity: str = "pairs") -> str:
    '''
    Save a pair structure (MI, concurrence, ...) to a JSON file
    `{folder}/{quantity}[_full]_graph_N{N}_index{gi}.json`, as a list of
    `{"source": a, "target": b, "weight": value}` records.

    Args:
        values (dict[tuple[int, int], float]): pair structure.
        N (int): number of nodes of the graph.
        gi (int): graph index (for the filename).
        full (bool): whether this is a full (all-pairs) structure.
        folder (str): output directory (default: current directory).
        quantity (str): name of the quantity, used as the filename prefix,
            e.g. "mi" or "concurrence".
    Returns:
        str: path of the written file.
    '''
    suffix = "_full" if full else ""
    filename = f"{folder}/{quantity}{suffix}_graph_N{N}_index{gi}.json"
    records = [{"source": a, "target": b, "weight": v} for (a, b), v in values.items()]
    with open(filename, "w") as f:
        json.dump(records, f, indent=2)
    return filename


def stats_of_mi(mis: dict[tuple[int, int], float]) -> str:
    '''
    Deprecated alias of pair_stats, kept for backward compatibility.
    '''
    warnings.warn("stats_of_mi is deprecated; use pair_stats", DeprecationWarning,
                  stacklevel=2)
    return pair_stats(mis)


def mi_to_json(mis: dict[tuple[int, int], float], N: int, gi: int,
               full: bool = False, folder: str = ".") -> None:
    '''
    Deprecated alias of pair_structure_to_json with quantity="mi" (same
    filenames as before: `{folder}/mi[_full]_graph_N{N}_index{gi}.json`).
    '''
    warnings.warn("mi_to_json is deprecated; use pair_structure_to_json(..., quantity='mi')",
                  DeprecationWarning, stacklevel=2)
    pair_structure_to_json(mis, N, gi, full=full, folder=folder, quantity="mi")
