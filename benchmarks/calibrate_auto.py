#!/usr/bin/env python
"""
Calibrate and check the `dense_max_n="auto"` rule (spinnet.entropy._choose_dense).

For every graph of a benchmark results file (default: the long profile) with
21 <= N <= 27 it:

- times the dense path afresh (contract the state once, trace every edge RDM);
- takes the network time from the results file (the network path is what the
  benchmark timed);
- computes the quantities the rule uses: the summed greedy contraction cost of
  the edge RDMs, and the cost of contracting the state.

It then fits the constants (network cost units per second, dense seconds per
amplitude per RDM) and prints, for each graph, the rule's choice, the faster
path and the time lost by a wrong choice.

    uv run python benchmarks/calibrate_auto.py [--results benchmarks/results/scaling_long.json]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import importlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import spinnet as sn                                    # noqa: E402
E = importlib.import_module("spinnet.entropy")  # the module, not sn.entropy()
from spinnet.network import (_doubled_network, _rho_from_sorted,  # noqa: E402
                             _sorted_state, adjacent_pairs, contract_state)
from bench_scaling import family_graph                   # noqa: E402


def costs(G):
    net = sn.flat_network(G)
    pairs = [tuple(sorted(e)) for e in adjacent_pairs(G)]
    c = 0.0
    for key in pairs:
        tn, row, col = _doubled_network(net, list(key))
        c += float(tn.contraction_tree(optimize="greedy", output_inds=tuple(row + col)).contraction_cost())
    state = float(net.contraction_tree(optimize="greedy", output_inds=net.outer_inds()).contraction_cost())
    return net, pairs, c, state


def time_dense(net, pairs):
    t0 = time.perf_counter()
    st = _sorted_state(contract_state(net))
    t1 = time.perf_counter()
    for p in pairs:
        _rho_from_sorted(*st, list(p))
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=str(HERE / "results" / "scaling_long.json"))
    args = ap.parse_args()
    recs = json.load(open(args.results))["records"]
    rows = []
    for r in recs:
        if r["mode"] != "edges" or not (E.AUTO_DENSE_MIN_N < r["N"] <= E.AUTO_DENSE_MAX_N):
            continue
        G = family_graph(r["family"], r["n"], r.get("seed") or 1)
        net, pairs, c_net, c_state = costs(G)
        t_state, t_traces = time_dense(net, pairs)
        rows.append(dict(name=f"{r['family']} N={r['N']} seed={r.get('seed')}", N=r["N"],
                         n=len(pairs), c_net=c_net, c_state=c_state,
                         t_state=t_state, t_traces=t_traces,
                         t_dense=t_state + t_traces, t_net=r["times"].get("network")))
        print(f"  measured {rows[-1]['name']}: dense {rows[-1]['t_dense']:.2f} s", file=sys.stderr)

    # Fits: dense trace time per amplitude per RDM; network cost units per
    # second (on cases well above the per-RDM overhead).
    s_per_amp = float(np.median([x["t_traces"] / (x["n"] * 2.0 ** x["N"]) for x in rows]))
    big = [x for x in rows if x["t_net"] and x["t_net"] > 2.0]
    rate = float(np.exp(np.median([math.log(x["c_net"] / (x["t_net"] - x["n"] * E.NET_S_PER_RDM))
                                   for x in big]))) if big else float("nan")
    print(f"fit: DENSE_S_PER_AMP = {s_per_amp:.2e} s   NET_COST_PER_S = 2^{math.log2(rate):.1f}"
          f"   (current: {E.DENSE_S_PER_AMP:.2e} s, 2^{math.log2(E.NET_COST_PER_S):.1f})")

    def est(x, s_amp, r):
        net = x["c_net"] / r + x["n"] * E.NET_S_PER_RDM
        dense = x["c_state"] / r + x["n"] * s_amp * 2.0 ** x["N"]
        return dense <= net

    for label, s_amp, r in (("current constants", E.DENSE_S_PER_AMP, E.NET_COST_PER_S),
                            ("fitted constants", s_per_amp, rate)):
        print(f"\n{label}:")
        right = total = 0
        for x in rows:
            pick_dense = est(x, s_amp, r)
            t_net = x["t_net"] if x["t_net"] is not None else math.inf
            best = min(x["t_dense"], t_net)
            got = x["t_dense"] if pick_dense else t_net
            total += 1
            right += got == best
            print(f"  {x['name']:28s} dense {x['t_dense']:7.2f} s  network {t_net:7.2f} s  "
                  f"auto -> {'dense  ' if pick_dense else 'network'}  x{got / best:.2f}")
        print(f"  faster path chosen in {right}/{total}")


if __name__ == "__main__":
    main()
