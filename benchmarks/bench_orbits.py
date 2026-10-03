"""
How much the automorphism-orbit reduction saves on real graph catalogues.

For every graph of a set of graph6 files (by default the exhaustive lists of
connected 4-regular simple graphs, graphs_N5.g6 ... ) it counts the number of
pair-RDM contractions needed for the edge MI structure and for the all-pairs
structure by the plain scan (|E|, N(N-1)/2) and by the symmetry-reduced scan
(number of pair orbits of Aut(G)), and the nauty time spent finding them.
Only nauty runs -- no tensor contraction -- so this is cheap.

    python benchmarks/bench_orbits.py --graph-dir .. --nmax 12          # quick
    python benchmarks/bench_orbits.py --graph-dir .. --nmax 14 --tag full
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import networkx as nx
import numpy as np

import spinnet_mi as sm
from spinnet_mi.symmetry import _autgrp, pair_orbit_reps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--graph-dir", default=".", help="directory with graphs_N*.g6")
    ap.add_argument("--nmax", type=int, default=12)
    ap.add_argument("--tag", default="quick")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.graph_dir, "graphs_N*.g6")),
                   key=lambda f: int(re.search(r"N(\d+)", f).group(1)))
    rows = []
    for f in files:
        N = int(re.search(r"N(\d+)", f).group(1))
        if N > args.nmax:
            continue
        graphs = nx.read_graph6(f)
        graphs = graphs if isinstance(graphs, list) else [graphs]
        e_plain, e_sym, p_plain, p_sym, vt, et = [], [], [], [], 0, 0
        t0 = time.perf_counter()
        for G in graphs:
            gens, _ = _autgrp(G)
            edges = sorted(tuple(sorted(e)) for e in G.edges())
            pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
            e_plain.append(len(edges))
            e_sym.append(len(set(pair_orbit_reps(edges, gens).values())))
            p_plain.append(len(pairs))
            p_sym.append(len(set(pair_orbit_reps(pairs, gens).values())))
            vt += sm.is_vertex_transitive(G)
            et += sm.is_edge_transitive(G)
        dt = time.perf_counter() - t0
        row = dict(N=N, n_graphs=len(graphs), vertex_transitive=vt, edge_transitive=et,
                   edges_plain=int(np.sum(e_plain)), edges_sym=int(np.sum(e_sym)),
                   pairs_plain=int(np.sum(p_plain)), pairs_sym=int(np.sum(p_sym)),
                   edges_sym_min=int(np.min(e_sym)), pairs_sym_min=int(np.min(p_sym)),
                   asymmetric=int(sum(1 for a, b in zip(p_sym, p_plain) if a == b)),
                   nauty_seconds=dt)
        rows.append(row)
        print(f"N={N:2d} graphs={len(graphs):6d} VT={vt:4d} ET={et:4d} "
              f"edge RDMs {row['edges_plain']:7d} -> {row['edges_sym']:7d}  "
              f"pair RDMs {row['pairs_plain']:8d} -> {row['pairs_sym']:8d}  "
              f"({dt:.1f} s)", flush=True)
    path = os.path.join(args.out, f"orbits_{args.tag}.json")
    with open(path, "w") as fh:
        json.dump(dict(rows=rows), fh, indent=1)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
