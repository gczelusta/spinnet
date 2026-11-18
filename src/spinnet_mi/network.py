"""
Building and contracting the spin-network tensor network.

Conventions (shared by the whole package, including `spinnet_mi.engine`):
- nodes are labelled 0..N-1; each 4-valent node contributes one iota tensor
  with an open qubit index 'k{i}' and four leg slots;
- a *leg index* is 4*node + slot, slot in {0, 1, 2, 3}, assigned to the edges
  of a node in the order the edge list visits them (`edges_to_pairs`);
- link tensors sit on edges and join two leg indices.

Graphs may be simple (`nx.Graph`) or multigraphs (`nx.MultiGraph`): parallel
links and self-loops are allowed everywhere in the package (a self-loop uses
two slots of its node; `G.degree` counts it twice). Pairs of nodes -- for MI,
RDMs and symmetry -- are always distinct nodes u != v, each listed once however
many links join them (`adjacent_pairs`).
"""

import re

import networkx as nx
import numpy as np
import quimb.tensor as qtn

from .tensors import get_iota, singlet


def index_sort_key(ix: str) -> tuple:
    '''
    Sort key putting index names in NUMERIC order of their digit groups.

    Plain `sorted` on quimb index names is lexicographic, so it orders
    'k0', 'k1', 'k10', 'k11', 'k2', ... -- silently permuting the axes of a
    dense state for N >= 11 (and of its qubit labels). This key gives
    'k0', 'k1', ..., 'k9', 'k10', 'k11', and keeps the 'k' legs before the
    boundary 'm{i}_4' legs.

    Args:
        ix (str): index name, e.g. 'k10' or 'm3_4'.

    Returns:
        tuple: comparable key, digit groups compared as integers and the rest
            as text (the two are tagged so they never compare against each other).
    '''
    return tuple((0, int(p)) if p.isdigit() else (1, p)
                 for p in re.split(r'(\d+)', ix))


def edges_to_pairs(edges: list[tuple[int, int]], N: int = None) -> list[tuple[int, int]]:
    '''
    Convert the edge list of a spin network to the list of leg-index pairs
    (links). Canonical version: leg
    index = 4*node + slot, slots consumed in edge-list order.

    Args:
        edges (list of tuple of int): Edges of the spin network.
        N (int): Number of nodes; default None computes it as len(edges)//2,
            valid for closed 4-regular graphs (no open edges).
    Returns:
        list of tuple of int: One (leg, leg) pair per edge.

    Repeated edges (parallel links) and self-loops (u, u) are allowed; a
    self-loop takes two consecutive slots of its node.

    Usage example:
        >>> edges_to_pairs([(0, 1), (0, 4), (0, 3), (0, 2), (1, 2), (1, 4), (1, 3), (2, 4), (2, 3), (3, 4)])
        [(0, 4), (1, 16), (2, 12), (3, 8), (5, 9), (6, 17), (7, 13), (10, 18), (11, 14), (15, 19)]
        >>> edges_to_pairs([(0, 0), (0, 0)])          # one node with two loops
        [(0, 1), (2, 3)]
    '''
    edges = list(edges)
    if N is None:
        N = len(edges) // 2
    counter = N * [0]
    pairs = []
    for e in edges:
        u, v = int(e[0]), int(e[1])
        # Take the slot at u before taking the one at v: for a self-loop (u == v)
        # the two ends must occupy two different slots of the same node.
        p = 4 * u + counter[u]
        counter[u] += 1
        q = 4 * v + counter[v]
        counter[v] += 1
        pairs.append((p, q))
    return pairs


def pairs_to_edges(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    '''
    Convert the list of leg-index pairs (links) back to the node edge list.

    Args:
        pairs (list of tuple of int): List of links.
    Returns:
        list of tuple of int: List of edges of the spin network.
    '''
    return [(p // 4, q // 4) for p, q in pairs]


def get_network(link_states: list[np.ndarray], pairs: list[tuple[int, int]],
                iota: np.ndarray, N: int = None, simplify: bool = False) -> qtn.TensorNetwork:
    '''
    Create the tensor network of a spin-network state from link states, links
    (leg-index pairs) and the intertwiner tensor.

    Args:
        link_states (list of np.ndarray): One (2, 2) link state per link.
        pairs (list of tuple of int): List of links (see edges_to_pairs).
        iota (np.ndarray): Intertwiner tensor, shape (2, 2, 2, 2, 2).
        N (int): Number of nodes; default None computes it as
            len(link_states)//2 (closed 4-regular network).
    Returns:
        qtn.TensorNetwork: Tensor network for |Psi>, open indices k0..k{N-1}.
    '''
    if N is None:
        N = len(link_states) // 2
    iotas = [qtn.Tensor(data=iota,
                        inds=['k' + str(i), 'm' + str(i) + '_1', 'm' + str(i) + '_2',
                              'm' + str(i) + '_3', 'm' + str(i) + '_4'],
                        tags=[str(i), 'i']) for i in range(N)]
    ghs = [qtn.Tensor(data=link_states[i],
                      inds=['g' + str(i) + '_1', 'g' + str(i) + '_2'],
                      tags=['gh']) for i in range(len(link_states))]
    for i, (p, q) in enumerate(pairs):
        qtn.connect(iotas[p // 4], ghs[i], p % 4 + 1, 0)
        qtn.connect(iotas[q // 4], ghs[i], q % 4 + 1, 1)
    tn = qtn.TensorNetwork(iotas + ghs)
    if simplify:
        tn.full_simplify_()
    return tn


def check_four_valent(G: nx.Graph) -> None:
    '''
    Raise ValueError unless G is a closed 4-valent (multi)graph with nodes
    labelled 0..N-1. Self-loops count twice towards the degree.
    '''
    N = G.number_of_nodes()
    if sorted(G.nodes()) != list(range(N)):
        raise ValueError("nodes must be labelled 0..N-1 "
                         "(use nx.convert_node_labels_to_integers)")
    bad = {v: d for v, d in G.degree() if d != 4}
    if bad:
        raise ValueError(f"every node must be 4-valent (a self-loop counts twice); "
                         f"degrees found: {bad}")


def adjacent_pairs(G: nx.Graph, full: bool = False) -> list[tuple[int, int]]:
    '''
    The node pairs probed by the MI / RDM functions.

    full=False: every pair of DISTINCT adjacent nodes, once, oriented and ordered
    as G.edges() first yields it (self-loops and repeated parallel links are
    skipped). For a simple graph without loops this is exactly list(G.edges()),
    so results keyed by these pairs are unchanged for simple graphs.

    full=True: all node pairs, as nx.complete_graph(N).edges() yields them.
    '''
    if full:
        return list(nx.complete_graph(G.number_of_nodes()).edges())
    seen, out = set(), []
    for e in G.edges():
        u, v = e[0], e[1]
        if u == v:
            continue
        key = (u, v) if u <= v else (v, u)
        if key not in seen:
            seen.add(key)
            out.append((u, v))
    return out


def is_simple(G: nx.Graph) -> bool:
    '''True if G has neither parallel links nor self-loops.'''
    if nx.number_of_selfloops(G):
        return False
    if G.is_multigraph():
        return all(G.number_of_edges(u, v) == 1 for u, v in G.edges())
    return True


def flat_network(G: nx.Graph, simplify: bool = False) -> qtn.TensorNetwork:
    '''
    Tensor network of the FLAT state (j=1/2, trivial holonomy) on the graph G:
    every link carries the singlet, every node the 4-valent j=1/2 iota.

    Args:
        G (nx.Graph or nx.MultiGraph): closed 4-valent graph, nodes labelled
            0..N-1; parallel links and self-loops are allowed.
        simplify (bool): Whether to simplify the tensor network.
    Returns:
        qtn.TensorNetwork: network for |Psi_Gamma>, open indices k0..k{N-1}.
    '''
    check_four_valent(G)
    pairs = edges_to_pairs(G.edges())
    link_states = [singlet() for _ in range(len(pairs))]
    return get_network(link_states, pairs, get_iota(), N=G.number_of_nodes(), simplify=simplify)


def get_path_optimizer():
    '''
    Default contraction-path strategy for the per-RDM network contraction (the
    large-N fallback in the *_structure functions, and the standalone
    partial_trace/entropy/mutual_info helpers).

    Returns the cheap, near-instant 'greedy' path finder. We deliberately do NOT
    default to cotengra's ReusableHyperOptimizer: each reduced density matrix has a
    different open-index set, so its cached path almost never hits, and one hyperopt
    *search* costs seconds -- thousands of times more than the tiny contraction it
    optimises.

    'greedy' (not opt_einsum's 'auto') because the doubled network has ~6N tensors,
    far above the size where 'auto' would run its expensive optimal/branch search --
    'auto' collapses to greedy there anyway, so it only adds dispatch overhead.
    For a genuinely large, high-treewidth single contraction you can still pass an
    explicit cotengra optimizer via `optimize=`.
    '''
    return 'greedy'


def contract_state(net: qtn.TensorNetwork) -> qtn.Tensor:
    '''
    Contract |Psi> ONCE into a single normalised dense Tensor over the outer
    indices k0..k_{N-1} (and any boundary legs). O(2^N) memory -- for small/
    moderate N only -- but once built, every reduced density matrix is a trivial
    two-tensor trace against it. Re-using this single contraction is dramatically
    faster than re-contracting the doubled network per RDM, so it is the default
    path below the dense cutoff (see entropy.mutual_information_structure).
    '''
    psi = net ^ ...
    psi = psi / (psi.H @ psi) ** 0.5
    return psi


def rho_from_state(psi: qtn.Tensor, keep: list[int]) -> np.ndarray:
    '''
    Reduced density matrix of `keep`, traced from a pre-contracted dense state
    tensor `psi` (see contract_state). The bra is psi.conj() with only the kept
    legs renamed, so the complementary legs are summed (traced).

    Args:
        psi (qtn.Tensor): dense, normalised state tensor from contract_state,
            with open indices k0..k{N-1}.
        keep (list[int]): node indices of the kept subsystem.

    Returns:
        np.ndarray: reduced density matrix, row/col ordered by sorted node index.
    '''
    keep = sorted(keep)
    row = [f'k{i}' for i in keep]
    col = [f'k{i}_b' for i in keep]
    bra = psi.conj().reindex({f'k{i}': f'k{i}_b' for i in keep})
    rho = (psi & bra).contract(output_inds=row + col)
    return rho.to_dense(row, col)


def reduce_rho(rho: np.ndarray, keep_positions: list[int],
               n_sites: int = None) -> np.ndarray:
    '''
    Trace a dense multi-qubit reduced density matrix down to a subset of its
    sites -- a pure array operation, no contraction.

    This is what makes the single-node RDMs free: rho_a = Tr_b rho_ab, so the
    *_structure functions contract only the PAIR density matrices and obtain
    every single-node one by tracing a 4x4 matrix.

    Args:
        rho (np.ndarray): density matrix of `n_sites` qubits, shape
            (2**n, 2**n), row/col ordered as in partial_trace / rho_from_state
            (i.e. by sorted node index).
        keep_positions (list[int]): POSITIONS (0-based, within rho's own site
            ordering -- not node labels) of the sites to keep.
        n_sites (int): number of qubits in rho; inferred from its shape if None.

    Returns:
        np.ndarray: reduced density matrix on the kept positions, shape
        (2**k, 2**k). Normalisation is inherited (the trace is unchanged).
    '''
    if n_sites is None:
        n_sites = int(round(np.log2(rho.shape[0])))
    keep = sorted(keep_positions)
    if len(keep) == n_sites:
        return rho
    # Row/col letters per site; traced sites share one letter (-> summed).
    row = [chr(ord('a') + i) for i in range(n_sites)]
    col = [chr(ord('A') + i) for i in range(n_sites)]
    for i in range(n_sites):
        if i not in keep:
            col[i] = row[i]
    out = ''.join(row[i] for i in keep) + ''.join(col[i] for i in keep)
    subs = ''.join(row) + ''.join(col) + '->' + out
    reduced = np.einsum(subs, rho.reshape((2,) * (2 * n_sites)))
    d = 2 ** len(keep)
    return reduced.reshape(d, d)


def get_state_tensor(network: qtn.TensorNetwork, normalize: bool = True) -> np.ndarray:
    '''
    Get the dense state vector from the tensor network.

    NOTE: this materialises the full 2^N state vector and does NOT scale to large
    N. For entropies/MI use partial_trace / entropy,
    which contract reduced density matrices directly from the network. Kept only
    for small-N inspection and debugging.

    Args:
        network (qtn.TensorNetwork): Tensor network of the spin-network state.
        normalize (bool): Whether to normalize the state vector. Default True.
    Returns:
        np.ndarray: State vector, axes ordered by the outer index names sorted
        NUMERICALLY (k0, k1, ..., k9, k10, ...; see `index_sort_key`), i.e. by
        node label -- not lexicographically.
    '''
    nodes = sorted(network.outer_inds(), key=index_sort_key)
    state = (network ^ ...).to_dense(nodes)
    if normalize:
        dot = (state.conj() * state).sum()
        state = state / np.sqrt(np.real(dot))
    return state


def partial_trace(net: qtn.TensorNetwork, keep: list[int],
                  keep_boundary: list[int] = None, optimize=None,
                  ask_before_contract: bool = False, progbar: bool = False) -> np.ndarray:
    '''
    Reduced density matrix of the kept subsystems, contracted DIRECTLY from the
    network |Psi> -- the full 2^N state vector is never built. The cost is set by
    the contraction width (treewidth) of the doubled network, not by 2^N, so this
    reaches large N on low-treewidth graphs (rings, tori, the symmetric families).

    The ket and bra share the index name of every *traced* node, which contracts
    (traces) it; kept-node indices stay open (the bra copy is renamed). All inner
    bonds of the bra are renamed first, so only the traced physical legs connect.

    Args:
        net (qtn.TensorNetwork): network for |Psi> with outer indices k0..k_{N-1}
            (and m{i}_4 for any open boundary links).
        keep (list[int]): node indices whose intertwiner (qubit) index is kept.
        keep_boundary (list[int]): open boundary-link indices m{i}_4 to keep (if any).
        optimize (str or cotengra optimizer): contraction path
            (default: get_path_optimizer()).

    Returns:
        np.ndarray: reduced density matrix, un-normalised (trace = <Psi|Psi>).
    '''
    if optimize is None:
        optimize = get_path_optimizer()
    keep = sorted(keep)
    keep_b = sorted(keep_boundary) if keep_boundary else []

    bra = net.conj()
    # Rename the bra's inner bonds so its internal structure does not contract
    # against the ket's; only shared *outer* (traced) legs remain to be summed.
    bra = bra.reindex({ix: ix + '_b' for ix in net.inner_inds()})
    # Kept legs get a distinct open index on the bra; traced legs keep the shared name.
    remap = {f'k{i}': f'k{i}_b' for i in keep}
    remap.update({f'm{i}_4': f'm{i}_4_b' for i in keep_b})
    bra = bra.reindex(remap)

    row = [f'k{i}' for i in keep] + [f'm{i}_4' for i in keep_b]
    col = [f'k{i}_b' for i in keep] + [f'm{i}_4_b' for i in keep_b]

    tn = net & bra
    out = tuple(row) + tuple(col)

    if progbar:
        print(f"Optimizing contraction tree...")
    tree = tn.contraction_tree(optimize=optimize, output_inds=out)
    if ask_before_contract:
        print(f"Contraction tree: {tree.describe(info='full')}")
        # tree.plot_contractions()
        input("Press Enter to start contraction...")
    if progbar:
        print(f"Contracting reduced density matrix of {keep} nodes...")
    data = tree.contract(tn.arrays, progbar=progbar)
    # return data
    rho = qtn.Tensor(data, inds=out)

    # rho = (net & bra).contract(optimize=optimize, output_inds=row + col)
    return rho.to_dense(row, col)
