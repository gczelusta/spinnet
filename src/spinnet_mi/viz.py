"""
Drawing and export helpers for MI structures.
"""

import json

import networkx as nx
import numpy as np

from .network import adjacent_pairs


def draw_mi_graph(G: nx.Graph, mis: dict[tuple[int, int], float], scale: float = 20,
                  full: bool = False, pos=None) -> None:
    '''
    Draw the graph with edge widths proportional to mutual information.

    Args:
        G (nx.Graph or nx.MultiGraph): graph to be drawn. Each pair of adjacent
            nodes is drawn once with its MI (parallel links and self-loops of a
            multigraph are not drawn separately).
        mis (dict[tuple[int, int], float]): MI structure (keys as returned by
            the *_structure functions, see network.adjacent_pairs).
        scale (float): scaling factor for edge widths.
        full (bool): if True draw all node pairs (mis must be a full structure).
        pos (dict): optional networkx layout (node -> position).
    '''
    H = nx.Graph()
    H.add_nodes_from(range(G.number_of_nodes()))
    H.add_weighted_edges_from([(u, v, scale * mis[(u, v)])
                               for u, v in adjacent_pairs(G, full=full)])
    widths = [H[u][v]['weight'] for u, v in H.edges()]
    if pos:
        nx.draw(H, with_labels=True, width=widths, pos=pos)
    else:
        nx.draw(H, with_labels=True, width=widths)


def stats_of_mi(mis: dict[tuple[int, int], float]) -> str:
    '''
    Mean and standard deviation of the MI values, formatted.
    '''
    return f'Mean: {np.mean(list(mis.values())):.2f} std: {np.std(list(mis.values())):.2f}'


def mi_to_json(mis: dict[tuple[int, int], float], N: int, gi: int,
               full: bool = False, folder: str = ".") -> None:
    '''
    Save an MI structure to a JSON file
    `{folder}/mi[_full]_graph_N{N}_index{gi}.json`.

    Args:
        mis (dict[tuple[int, int], float]): MI structure.
        N (int): number of nodes of the graph.
        gi (int): graph index (for the filename).
        full (bool): whether this is a full (all-pairs) structure.
        folder (str): output directory (default: current directory).
    '''
    if full:
        filename = f"{folder}/mi_full_graph_N{N}_index{gi}.json"
    else:
        filename = f"{folder}/mi_graph_N{N}_index{gi}.json"
    mis_json = [{"source": a, "target": b, "weight": v} for (a, b), v in mis.items()]
    with open(filename, "w") as f:
        json.dump(mis_json, f, indent=2)
