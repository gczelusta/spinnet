"""
Wall-time scaling of the three exact MI strategies of spinnet.

For each graph family and size it times the edge MI structure (and, with
`full`, the all-pairs structure) computed by

  dense      contract |Psi> once, trace every pair RDM from it
             (mutual_information_structure, dense_max_n large);
  network    contract every pair RDM from the doubled ket-bra network
             (mutual_information_structure, dense_max_n=0);
  network+sym  as `network`, but one RDM per pair orbit of Aut(G)
             (mutual_information_structure_symmetric, dense_max_n=0);
  dense+sym  as `dense`, one RDM per pair orbit;
  auto       the library default (mutual_information_structure,
             dense_max_n="auto"): dense or network, picked per graph from
             contraction costs, including the time of that estimate;

and records the number of RDM contractions each one performs, the greedy
contraction width log2(largest intermediate) of one edge RDM of the doubled
network, and the hardware/software environment.

Profiles:
  pi     what a 4 GiB Raspberry Pi survives (W(n,2) to N=30, T(n,n) to N=16):
         the numbers in the CPC manuscript as first drafted;
  quick  a laptop with >= 16 GiB RAM (minutes), adds random graphs;
  long   a desktop with >= 24 GiB RAM (a few hours): random graphs to N=32
         with five seeds, to see where the per-RDM network path overtakes the
         dense one; W(n,2) to N=60, tori to N=49; dense states up to N=27 (the
         library's default dense_max_n);
  full   the production benchmark, meant for a workstation with >= 32 GiB
         (hours): larger N, all-pairs structures, more random graphs, repeats.

With `timeout`, every timed call runs in a separate worker process that is
killed after `timeout` seconds or when it exceeds `mem_limit_gib` of address
space; such a call is recorded under "timeouts" or "errors" instead of
stalling or freezing the machine. With `width_cap`, the network methods are
skipped for a graph whose widest pair RDM (greedy path) has more than
2^width_cap entries. The +sym methods are skipped for graphs without
automorphisms, where they repeat the plain ones.

A method is dropped from a family once one size exceeds the profile's per-call
`budget` seconds (larger sizes would only be slower), after all seeds of that
size have run, so every size has the same seeds; a profile always terminates. Every timing is checked against the dense/network
reference: all methods must agree to 1e-10 bits or the run aborts.

    python benchmarks/bench_scaling.py --profile quick
    python benchmarks/bench_scaling.py --profile full --resume   # after a crash
    python benchmarks/bench_scaling.py --profile long --resume --methods dense dense+sym auto
        # rerun only these methods on the existing records (after a change to them)
    python benchmarks/bench_scaling.py --profile full --out benchmarks/results
"""

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import datetime, timezone

import networkx as nx
import numpy as np

import spinnet as sn
from spinnet.entropy import AUTO_DENSE_MAX_N
from spinnet.symmetry import _autgrp, pair_orbit_reps

PROFILES = {
    # What a 4 GiB Raspberry Pi survives (the draft's numbers). Larger sizes --
    # T(5,5), dense states at N >= 22 -- swap and freeze such a machine.
    "pi": dict(
        families={
            "W(n,2)": list(range(3, 16)),            # N = 6 .. 30
            "T(n,n)": [3, 4],                        # N = 9, 16
        },
        modes=["edges"],
        dense_cap=22,          # 2^22 amplitudes = 64 MiB (+ temporaries)
        budget=30.0,
        repeats=1,
        random_seeds=[1],
    ),
    # A laptop with >= 16 GiB RAM: minutes.
    "quick": dict(
        families={
            "W(n,2)": list(range(3, 21)),            # N = 6 .. 40
            "T(n,n)": [3, 4, 5],                     # N = 9, 16, 25
            "random": list(range(8, 23, 2)),         # N = 8 .. 22
        },
        modes=["edges"],
        dense_cap=24,          # 2^24 amplitudes = 256 MiB
        budget=120.0,
        repeats=1,
        random_seeds=[1, 2],
    ),
    # A desktop with >= 24 GiB RAM: a few hours. Every call is isolated and
    # killed after `timeout` s; widths above 2^28 entries (2 GiB per tensor)
    # are not attempted on the network path.
    "long": dict(
        families={
            "W(n,2)": list(range(3, 31)),            # N = 6 .. 60
            "T(n,n)": [3, 4, 5, 6, 7],               # N = 9 .. 49
            "random": list(range(8, 33, 2)),         # N = 8 .. 32
        },
        modes=["edges"],
        dense_cap=27,          # 2^27 amplitudes = 1 GiB, the default dense_max_n
        budget=600.0,
        timeout=600.0,
        mem_limit_gib=16,
        width_cap=28,
        repeats=1,
        random_seeds=[1, 2, 3, 4, 5],
    ),
    "full": dict(
        families={
            "W(n,2)": list(range(3, 26)),            # N = 6 .. 50
            "T(n,n)": [3, 4, 5, 6, 7],               # N = 9 .. 49
            "random": list(range(8, 33, 2)),         # N = 8 .. 32
        },
        modes=["edges", "full"],
        dense_cap=30,          # 2^30 amplitudes = 16 GiB: needs >= 32 GiB RAM
        budget=3600.0,
        repeats=3,
        random_seeds=[1, 2, 3],
    ),
}

# Orbit-reduced variants run first: their time per contraction predicts the
# plain scan (same RDMs, more of them), which is skipped when the prediction
# exceeds the budget instead of being discovered the hard way.
METHODS = ["dense+sym", "network+sym", "dense", "network", "auto"]


def family_graph(family: str, n: int, seed: int = 1) -> nx.Graph:
    if family == "W(n,2)":
        G = nx.circulant_graph(2 * n, [1, n - 1])   # W(6,2) = C12(1,5)
    elif family == "T(n,n)":
        G = nx.grid_2d_graph(n, n, periodic=True)
    elif family == "random":
        G = nx.random_regular_graph(4, n, seed=seed)
    else:
        raise ValueError(family)
    return nx.convert_node_labels_to_integers(G)


def contraction_width(G: nx.Graph) -> float:
    '''log2 of the largest intermediate tensor of one edge RDM (greedy path).'''
    net = sn.flat_network(G)
    a, b = sorted(next(iter(G.edges())))
    bra = net.conj().reindex({ix: ix + '_b' for ix in net.inner_inds()})
    bra = bra.reindex({f'k{a}': f'k{a}_b', f'k{b}': f'k{b}_b'})
    out = (f'k{a}', f'k{b}', f'k{a}_b', f'k{b}_b')
    tree = (net & bra).contraction_tree(optimize='greedy', output_inds=out)
    return float(tree.contraction_width())


def max_pair_width(G: nx.Graph) -> float:
    '''Largest contraction width (greedy) over the edge RDMs of G.'''
    net = sn.flat_network(G)
    bra0 = net.conj().reindex({ix: ix + '_b' for ix in net.inner_inds()})
    w = 0.0
    for a, b in sorted({tuple(sorted(e)) for e in G.edges()}):
        bra = bra0.reindex({f'k{a}': f'k{a}_b', f'k{b}': f'k{b}_b'})
        out = (f'k{a}', f'k{b}', f'k{a}_b', f'k{b}_b')
        tree = (net & bra).contraction_tree(optimize='greedy', output_inds=out)
        w = max(w, float(tree.contraction_width()))
    return w


def _limit_memory(gib):
    if gib:
        import resource
        lim = int(gib * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))


class Worker:
    '''One spawned worker process for timed calls, replaced after a timeout.'''

    def __init__(self, mem_gib):
        self.mem_gib = mem_gib
        self._start()

    def _start(self):
        self.ex = ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"),
                                      initializer=_limit_memory,
                                      initargs=(self.mem_gib,))

    def _kill(self):
        for proc in list(getattr(self.ex, "_processes", {}).values()):
            proc.kill()
        self.ex.shutdown(wait=False, cancel_futures=True)
        self._start()

    def run(self, timeout, *args):
        '''(seconds, mi), or ("timeout", None) / ("error: ...", None).'''
        fut = self.ex.submit(run_method, *args)
        try:
            return fut.result(timeout=timeout)
        except FutureTimeout:
            self._kill()
            return "timeout", None
        except Exception as exc:                    # MemoryError, killed worker
            self._kill()
            return f"error: {type(exc).__name__}", None


def run_method(method: str, G: nx.Graph, full: bool, dense_cap: int):
    net = sn.flat_network(G)
    dense = method.startswith("dense")
    dmn = "auto" if method == "auto" else (dense_cap if dense else 0)
    fn = (sn.mutual_information_structure_symmetric if method.endswith("+sym")
          else sn.mutual_information_structure)
    t0 = time.perf_counter()
    mi = fn(net, G, full=full, dense_max_n=dmn)
    return time.perf_counter() - t0, mi


def n_contractions(G: nx.Graph, method: str, full: bool) -> int:
    N = G.number_of_nodes()
    pairs = ([(a, b) for a in range(N) for b in range(a + 1, N)] if full
             else sorted(tuple(sorted(e)) for e in G.edges()))
    n = len(pairs)
    if method.endswith("+sym"):
        gens, _ = _autgrp(G)
        n = len(set(pair_orbit_reps(pairs, gens).values()))
    # The dense path contracts the state once; its RDMs are traces.
    return n + (1 if method.startswith("dense") else 0)


def environment() -> dict:
    import importlib.metadata as md
    vers = {}
    for p in ["spinnet", "quimb", "cotengra", "numpy", "networkx", "pynauty"]:
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith(("model name", "model")):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem = None
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        pass
    return dict(python=platform.python_version(), platform=platform.platform(),
                machine=platform.machine(), cpu=cpu, cores=os.cpu_count(),
                mem_gib=round(mem, 1) if mem else None, versions=vers,
                date=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    ap.add_argument("--families", nargs="*", help="subset of families to run")
    ap.add_argument("--resume", action="store_true",
                    help="keep the records already in the output file, run the rest")
    ap.add_argument("--methods", nargs="*", choices=METHODS,
                    help="with --resume: rerun these methods on the existing records "
                         "(replacing their results) and run only them on new ones")
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"scaling_{args.profile}.json")

    res = dict(profile=args.profile, settings={k: v for k, v in prof.items()},
               environment=environment(), records=[])
    done = {}
    if args.resume and os.path.exists(path):
        with open(path) as fh:
            res["records"] = json.load(fh)["records"]
        done = {(r["family"], r["N"], r["seed"], r["mode"]): r for r in res["records"]}
    families = args.families or list(prof["families"])
    worker = Worker(prof.get("mem_limit_gib")) if prof.get("timeout") else None
    for mode in prof["modes"]:
        full = mode == "full"
        for fam in families:
            seeds = prof["random_seeds"] if fam == "random" else [None]
            dropped: set[str] = set()
            for n in prof["families"][fam]:
                exceeded: set[str] = set()     # dropped after all seeds of this n
                for seed in seeds:
                    G = family_graph(fam, n, seed or 1)
                    N = G.number_of_nodes()
                    rerun = set(args.methods or ())
                    old = done.get((fam, N, seed, mode))
                    if old is not None:
                        kept = [m for m in METHODS if m not in rerun]
                        exceeded |= {m for m, t in old["times"].items()
                                     if m in kept and t > prof["budget"]}
                        exceeded |= {m for m, v in old.get("skipped", {}).items()
                                     if m in kept and not isinstance(v, str)}   # predicted time
                        exceeded |= {m for m in old.get("timeouts", {}) if m in kept}
                        exceeded |= {m for m in old.get("errors", {}) if m in kept}
                        if not rerun:
                            continue
                        rec = old
                        for key in ("times", "contractions", "skipped", "timeouts", "errors"):
                            rec.setdefault(key, {})
                            for m in rerun:
                                rec[key].pop(m, None)
                        rec["not_applicable"] = [m for m in rec.get("not_applicable", [])
                                                 if m not in rerun]
                    else:
                        rec = dict(family=fam, n=n, seed=seed, N=N, mode=mode,
                                   width=contraction_width(G),
                                   vertex_transitive=sn.is_vertex_transitive(G),
                                   edge_transitive=sn.is_edge_transitive(G),
                                   times={}, contractions={}, skipped={},
                                   timeouts={}, errors={}, not_applicable=[])
                    no_aut = not _autgrp(G)[0]
                    if prof.get("width_cap") and "width_max" not in rec:
                        rec["width_max"] = max_pair_width(G)
                    ref = None
                    for m in METHODS:
                        if rerun and m not in rerun:
                            continue
                        if m in dropped or (m.startswith("dense") and N > prof["dense_cap"]):
                            continue
                        if worker and m.endswith("+sym") and no_aut:
                            rec["not_applicable"].append(m)   # same as the plain scan
                            continue
                        forced_network = m.startswith("network") or (
                            m == "auto" and N > AUTO_DENSE_MAX_N)
                        if (forced_network and prof.get("width_cap")
                                and rec["width_max"] > prof["width_cap"]):
                            rec["skipped"][m] = f"width {rec['width_max']:.0f}"
                            continue
                        sym = m + "+sym"
                        if m == "network" and sym in rec["times"]:
                            est = (rec["times"][sym] * n_contractions(G, m, full)
                                   / n_contractions(G, sym, full))
                            if est > prof["budget"]:
                                rec["skipped"][m] = est   # predicted seconds
                                exceeded.add(m)
                                continue
                        ts = []
                        for _ in range(prof["repeats"]):
                            if worker:
                                t, mi = worker.run(prof["timeout"], m, G, full,
                                                   prof["dense_cap"])
                            else:
                                t, mi = run_method(m, G, full, prof["dense_cap"])
                            if mi is None:
                                break
                            ts.append(t)
                        if mi is None:
                            if t == "timeout":
                                rec["timeouts"][m] = prof["timeout"]
                                exceeded.add(m)
                            else:
                                rec["errors"][m] = t
                                exceeded.add(m)       # larger N will not fit either
                            continue
                        if ref is None:
                            ref = mi
                        err = max(abs(mi[k] - ref[k]) for k in ref)
                        if err > 1e-10:
                            print(f"MISMATCH {fam} n={n} {m}: {err:.2e}", file=sys.stderr)
                            return 1
                        rec["times"][m] = min(ts)
                        rec["contractions"][m] = n_contractions(G, m, full)
                        if min(ts) > prof["budget"]:
                            exceeded.add(m)
                    print(f"{mode:5s} {fam:7s} N={N:3d} seed={seed} w={rec['width']:5.1f} "
                          + "  ".join(f"{m}={t:8.3f}s" for m, t in rec["times"].items())
                          + "".join(f"  {m}=TIMEOUT" for m in rec["timeouts"])
                          + "".join(f"  {m}={e}" for m, e in rec["errors"].items())
                          + "".join(f"  {m} skipped ({why})" for m, why in rec["skipped"].items()),
                          flush=True)
                    if old is None:
                        res["records"].append(rec)
                    with open(path, "w") as fh:     # keep partial results
                        json.dump(res, fh, indent=1)
                dropped |= exceeded
                if all(m in dropped or (m.startswith("dense") and N >= prof["dense_cap"])
                       for m in METHODS):
                    break                       # nothing left that could run
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
