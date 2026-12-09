"""
Drawing and export helpers for pair structures: dicts {pair: value} such as
the mutual information or the concurrence of node pairs.
"""

import json
import warnings

import networkx as nx
import numpy as np

from .network import adjacent_pairs


def _pair_value(values: dict, u: int, v: int) -> float:
    '''
    Value of the unordered pair {u, v} in a pair dict keyed in either
    orientation: `G.edges()` orientation (`*_structure`) or canonical (`*_from_rdms`).

    Args:
        values (dict[tuple[int, int], float]): pair structure.
        u (int): first node (or region index).
        v (int): second node (or region index).

    Returns:
        float: `values[(u, v)]` if present, else `values[(v, u)]`.

    Raises:
        KeyError: if neither orientation is a key of `values`.
    '''
    if (u, v) in values:
        return values[(u, v)]
    if (v, u) in values:
        return values[(v, u)]
    raise KeyError(f"no value for the pair {(u, v)} (in either orientation)")


def draw_pair_structure(G: nx.Graph, values: dict[tuple[int, int], float],
                        scale: float = 20, full: bool = False, pos=None) -> None:
    '''
    Draw the graph with edge widths proportional to a pair quantity: the
    mutual information (`mi_from_graph`, `mutual_information_structure`), the
    concurrence (`concurrence_from_graph`, `concurrence_structure`), or any other
    `{pair: value}` dict with the same keys (`entanglement.pair_structure`).
    The drawing goes to the current matplotlib axes; nothing is returned.

    Args:
        G (nx.Graph or nx.MultiGraph): graph to be drawn. Each pair of adjacent
            nodes is drawn once with its value (parallel links and self-loops of
            a multigraph are not drawn separately).
        values (dict[tuple[int, int], float]): pair structure, keyed in
            `G.edges()` orientation (`*_structure` functions, see
            `network.adjacent_pairs`) or canonically (`*_from_rdms`).
        scale (float): scaling factor for edge widths (line width =
            `scale * value`; default 20).
        full (bool): if True draw all node pairs (values must be a full
            structure). Default False.
        pos (dict): optional networkx layout (node -> position); networkx's
            default layout if None or empty.

    Raises:
        KeyError: if `values` has no entry (in either orientation) for a
            drawn pair, e.g. a structure computed without `full` drawn with it.

    Caveats:
        - Nodes are drawn as `0..N-1`, so G must be labelled `0..N-1`.
    '''
    H = nx.Graph()
    H.add_nodes_from(range(G.number_of_nodes()))
    H.add_weighted_edges_from([(u, v, scale * _pair_value(values, u, v))
                               for u, v in adjacent_pairs(G, full=full)])
    widths = [H[u][v]['weight'] for u, v in H.edges()]
    if pos:
        nx.draw(H, with_labels=True, width=widths, pos=pos)
    else:
        nx.draw(H, with_labels=True, width=widths)


def draw_region_structure(G: nx.Graph, regions: list[list[int]],
                          values: dict[tuple[int, int], float],
                          entropies: dict[int, float] = None, pos=None,
                          scale: float = 10, node_scale: float = 1000,
                          show_graph: bool = True, edge_labels: bool = True,
                          cmap: str = "tab10", ax=None):
    '''
    Draw correlations between regions (`entanglement.region_structure`): one
    disc per region, placed at the mean position of its nodes, with line widths
    proportional to the region-pair values and disc areas proportional to the
    region entropies; optionally over the graph with nodes coloured by region.

    Args:
        G (nx.Graph or nx.MultiGraph): the graph.
        regions (list[list[int]]): node sets, as passed to region_structure.
        values (dict[tuple[int, int], float]): `{(i, j): value}` for region
            indices, $i < j$ (first output of `region_structure`).
        entropies (dict[int, float]): `{i: S(R_i)}`, the entropies $S(R_i)$;
            equal disc sizes (`0.5 * node_scale`) if None (default) or empty
            (the `{}` returned by `region_structure(..., entropies=False)`).
        pos (dict): node -> position. The default (spring layout, seed 0) may
            put a region's nodes far apart; a layout that follows the geometry
            of the graph gives meaningful region positions.
        scale (float): line width per unit of value (default 10).
        node_scale (float): disc area per bit of entropy (default 1000).
        show_graph (bool): draw the graph underneath, nodes coloured by region
            (nodes in no region grey). Default True.
        edge_labels (bool): write the values on the lines (3 decimals;
            default True).
        cmap (str): matplotlib colormap for the regions (default "tab10";
            colours repeat beyond its size).
        ax (matplotlib.axes.Axes): axes to draw on (default: current axes).

    Returns:
        matplotlib.axes.Axes: the axes, with the axis frame turned off.

    Caveats:
        - The underlying graph is drawn as a simple graph: parallel links are
          merged and self-loops omitted.
    '''
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.gca()
    if pos is None:
        pos = nx.spring_layout(G, seed=0)
    colours = plt.get_cmap(cmap)
    region_of = {v: i for i, R in enumerate(regions) for v in R}
    if show_graph:
        H = nx.Graph(G)
        H.remove_edges_from(list(nx.selfloop_edges(H)))
        nx.draw_networkx(H, pos, ax=ax, node_size=120, font_size=7, edge_color="0.8",
                         node_color=[colours(region_of[v] % colours.N) if v in region_of
                                     else "0.85" for v in H])
    centre = {i: np.mean([pos[v] for v in R], axis=0) for i, R in enumerate(regions)}
    Q = nx.Graph()
    Q.add_nodes_from(range(len(regions)))
    Q.add_edges_from(values)
    sizes = ([node_scale * entropies[i] for i in Q] if entropies
             else [0.5 * node_scale] * len(regions))
    nx.draw_networkx_edges(Q, centre, ax=ax, width=[scale * _pair_value(values, *e) for e in Q.edges()],
                           alpha=0.7)
    nx.draw_networkx_nodes(Q, centre, ax=ax, node_size=sizes, alpha=0.6,
                           node_color=[colours(i % colours.N) for i in Q])
    nx.draw_networkx_labels(Q, centre, ax=ax, labels={i: f"R{i}" for i in Q})
    if edge_labels:
        nx.draw_networkx_edge_labels(Q, centre, ax=ax, font_size=8,
                                     edge_labels={e: f"{_pair_value(values, *e):.3f}"
                                                  for e in Q.edges()})
    ax.set_axis_off()
    return ax


def draw_mi_graph(G: nx.Graph, mis: dict[tuple[int, int], float], scale: float = 20,
                  full: bool = False, pos=None) -> None:
    '''
    Deprecated alias of `draw_pair_structure`, kept for backward compatibility.
    The drawing goes to the current matplotlib axes; nothing is returned.

    Args:
        G (nx.Graph or nx.MultiGraph): graph to be drawn.
        mis (dict[tuple[int, int], float]): pair structure (e.g. the MI),
            forwarded as `draw_pair_structure`'s `values`.
        scale (float): scaling factor for edge widths (default 20).
        full (bool): if True draw all node pairs (default False).
        pos (dict): optional networkx layout (node -> position).

    Caveats:
        - Deprecated: emits a DeprecationWarning; use `draw_pair_structure`.
    '''
    warnings.warn("draw_mi_graph is deprecated; use draw_pair_structure, which draws "
                  "any pair quantity (MI, concurrence, ...)", DeprecationWarning,
                  stacklevel=2)
    draw_pair_structure(G, mis, scale=scale, full=full, pos=pos)


def pair_stats(values: dict[tuple[int, int], float]) -> str:
    '''
    Mean and standard deviation of the values of a pair structure (MI,
    concurrence, ...), formatted.

    Args:
        values (dict[tuple[int, int], float]): pair structure `{pair: value}`
            with scalar values.

    Returns:
        str: `"Mean: <mean> std: <std>"` with two decimals; the standard
            deviation is the population one (numpy `ddof=0`).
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
            e.g. "mi" or "concurrence" (default "pairs").

    Returns:
        str: path of the written file.

    Caveats:
        - `folder` must exist (it is not created), and an existing file of
          the same name is overwritten.
    '''
    suffix = "_full" if full else ""
    filename = f"{folder}/{quantity}{suffix}_graph_N{N}_index{gi}.json"
    records = [{"source": a, "target": b, "weight": v} for (a, b), v in values.items()]
    with open(filename, "w") as f:
        json.dump(records, f, indent=2)
    return filename


def stats_of_mi(mis: dict[tuple[int, int], float]) -> str:
    '''
    Deprecated alias of `pair_stats`, kept for backward compatibility.

    Args:
        mis (dict[tuple[int, int], float]): pair structure, forwarded to
            `pair_stats`.

    Returns:
        str: `"Mean: <mean> std: <std>"` with two decimals (`pair_stats`).

    Caveats:
        - Deprecated: emits a DeprecationWarning; use `pair_stats`.
    '''
    warnings.warn("stats_of_mi is deprecated; use pair_stats", DeprecationWarning,
                  stacklevel=2)
    return pair_stats(mis)


def mi_to_json(mis: dict[tuple[int, int], float], N: int, gi: int,
               full: bool = False, folder: str = ".") -> str:
    '''
    Deprecated alias of `pair_structure_to_json` with `quantity="mi"` (same
    filenames as before: `{folder}/mi[_full]_graph_N{N}_index{gi}.json`).

    Args:
        mis (dict[tuple[int, int], float]): MI structure.
        N (int): number of nodes of the graph.
        gi (int): graph index (for the filename).
        full (bool): whether this is a full (all-pairs) structure (default
            False).
        folder (str): output directory (default: current directory).

    Returns:
        str: the path of the written file.

    Caveats:
        - Deprecated: emits a DeprecationWarning; use
          `pair_structure_to_json(..., quantity="mi")`.
    '''
    warnings.warn("mi_to_json is deprecated; use pair_structure_to_json(..., quantity='mi')",
                  DeprecationWarning, stacklevel=2)
    return pair_structure_to_json(mis, N, gi, full=full, folder=folder, quantity="mi")
