"""
Turn benchmark results into the figures and number macros of the CPC paper.

Reads   benchmarks/results/scaling_{full,long,quick,small}.json  (largest available)
        benchmarks/results/orbits_{full,quick}.json    (full preferred)
        tests/test_mi.py, src/spinnet/            (counts for the text)
Writes  <paper>/figures/fig_scaling.pdf, fig_width.pdf, fig_orbits.pdf
        <paper>/generated/version.tex, numbers.tex

Every number quoted in the manuscript that can change when the library or the
hardware changes comes from here, so re-running the benchmarks on new hardware
and then this script updates the paper without hand edits.

    python benchmarks/make_paper_assets.py --paper ../CPC_spinnet
"""

import argparse
import glob
import importlib
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

import spinnet as sn  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Categorical slots 1-3 of a palette validated for colour-vision deficiency
# (all-pairs CVD dE >= 9.2); identity is always doubled by marker/line style.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

STYLE = {  # method -> (colour, marker, linestyle, filled, label)
    "dense":       (BLUE,   "o", "-",  True,  "dense-once"),
    "dense+sym":   (BLUE,   "s", "--", False, "dense-once + orbits"),
    "network":     (ORANGE, "o", "-",  True,  "per-RDM network"),
    "network+sym": (ORANGE, "s", "--", False, "per-RDM network + orbits"),
}
# "auto" is benchmarked (its ratios to the faster path go into the macros) but
# not drawn: it lies on the lower of the dense and network curves.
FAMILY_COLOUR = {"W(n,2)": BLUE, "T(n,n)": ORANGE, "random": AQUA}
FAMILY_MARKER = {"W(n,2)": "o", "T(n,n)": "s", "random": "^"}
FAMILY_TEX = {"W(n,2)": r"$W(n,2)$", "T(n,n)": r"$T_{n,n}$",
              "random": "random 4-regular"}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "pdf.fonttype": 42, "ps.fonttype": 42,    # embed TrueType fonts
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


# No CreationDate in the PDF metadata, so regenerating the figures from the
# same data gives byte-identical files (no spurious changes in the paper's git).
PDF_METADATA = {"CreationDate": None}


def save(fig, path: str) -> None:
    fig.savefig(path, metadata=PDF_METADATA)


def load(kind: str):
    for prof in ("full", "long", "quick", "small"):
        p = os.path.join(HERE, "results", f"{kind}_{prof}.json")
        if os.path.exists(p):
            with open(p) as fh:
                return prof, json.load(fh)
    return None, None


def records(data, family, mode="edges"):
    """Per-N records of one family; random graphs averaged over seeds."""
    by_n: dict[int, list] = {}
    for r in data["records"]:
        if r["family"] == family and r["mode"] == mode:
            by_n.setdefault(r["N"], []).append(r)
    return dict(sorted(by_n.items()))


def median_time(rs, m):
    """Median wall time of method m over the seeds of one size.

    A seed on which m timed out, failed or was skipped counts as slower than
    every finished one, so the median is finite only if at least half of the
    seeds finished: dropping the slow seeds would bias the curve downwards.
    Single-seed families get their one time.
    """
    ts = sorted(r["times"].get(m, np.inf) for r in rs)
    k = len(ts)
    return ts[k // 2] if k % 2 else 0.5 * (ts[k // 2 - 1] + ts[k // 2])


def curve(recs, m):
    """(N, median time) for the sizes where the median of m is finite."""
    pts = [(N, median_time(rs, m)) for N, rs in recs.items()]
    return [N for N, t in pts if np.isfinite(t)], [t for N, t in pts if np.isfinite(t)]


def crossing(recs, slow="network", fast="dense"):
    """Smallest N from which the median of `slow` beats that of `fast`."""
    for N, rs in recs.items():
        a, b = median_time(rs, slow), median_time(rs, fast)
        if np.isfinite(a) and np.isfinite(b) and a < b:
            return N
    return None


def fig_scaling(data, path):
    fams = [f for f in ("W(n,2)", "T(n,n)", "random")
            if any(r["family"] == f for r in data["records"])]
    fig, axes = plt.subplots(1, len(fams), figsize=(7.0, 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, fam in zip(axes, fams):
        recs = records(data, fam)
        for m, (c, mk, ls, filled, lab) in STYLE.items():
            if fam == "random" and m.endswith("+sym"):
                continue        # no automorphisms: identical to the plain scan
            xs, ys = curve(recs, m)
            if xs:
                ax.plot(xs, ys, color=c, marker=mk, ls=ls, label=lab,
                        mfc=c if filled else "white", mec=c, zorder=2)
            if any(len(rs) > 1 for rs in recs.values()):     # every seed
                # Faint where the size has a median; open and labelled where it
                # has none (fewer than half of the seeds finished), so a lone
                # graph is not read as typical of its size.
                with_med = [(N, r["times"][m]) for N, rs in recs.items() for r in rs
                            if m in r["times"] and np.isfinite(median_time(rs, m))]
                lone = [(N, r["times"][m]) for N, rs in recs.items() for r in rs
                        if m in r["times"] and not np.isfinite(median_time(rs, m))]
                if with_med:
                    ax.scatter(*zip(*with_med), s=6, color=c, alpha=0.3, lw=0, zorder=1)
                if lone:
                    ax.scatter(*zip(*lone), s=14, facecolors="white", edgecolors=c,
                               lw=0.9, zorder=2, label="single seed (no median)")
        ax.set_yscale("log")
        ax.set_xlabel("number of nodes $N$")
        ax.set_title(FAMILY_TEX[fam], fontsize=8)
    axes[0].set_ylabel("wall time, edge MI structure [s]")
    legend = {}                 # every panel's entries, first occurrence wins
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(lab, h)
    fig.legend(list(legend.values()), list(legend), frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.31)
    save(fig, path)
    plt.close(fig)


def fig_width(data, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for fam in ("W(n,2)", "T(n,n)", "random"):
        recs = records(data, fam)
        if not recs:
            continue
        xs = list(recs)
        ys = [np.mean([r["width"] for r in recs[N]]) for N in xs]
        ax.plot(xs, ys, color=FAMILY_COLOUR[fam], marker=FAMILY_MARKER[fam],
                label=FAMILY_TEX[fam])
    xs = np.array(ax.get_xlim())
    ax.plot(xs, xs, color=MUTED, lw=0.8, ls=":", label=r"dense state vector ($\log_2 = N$)")
    ax.set_xlabel("number of nodes $N$")
    ax.set_ylabel(r"contraction width $\log_2$(largest tensor)")
    ax.legend(frameon=False)
    save(fig, path)
    plt.close(fig)


def fig_orbits(data, path):
    rows = data["rows"]
    N = [r["N"] for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(N, [r["pairs_plain"] / r["n_graphs"] for r in rows], color=ORANGE,
            marker="o", label="all pairs, plain")
    ax.plot(N, [r["pairs_sym"] / r["n_graphs"] for r in rows], color=ORANGE,
            marker="s", ls="--", mfc="white", label="all pairs, orbits")
    ax.plot(N, [r["edges_plain"] / r["n_graphs"] for r in rows], color=BLUE,
            marker="o", label="edges, plain")
    ax.plot(N, [r["edges_sym"] / r["n_graphs"] for r in rows], color=BLUE,
            marker="s", ls="--", mfc="white", label="edges, orbits")
    ax.set_yscale("log")
    ax.set_xlabel("number of nodes $N$")
    ax.set_ylabel("pair RDMs contracted per graph (mean)")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    save(fig, path)
    plt.close(fig)


def tex_num(x: float, digits: int = 2) -> str:
    """Scientific notation as \\num-free LaTeX: 8.9\\times10^{-16}."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10**e
    if -2 <= e <= 3:
        return f"{x:.{digits}g}"
    return rf"{m:.{digits - 1}f}\times10^{{{e}}}"


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def write_version(gen: str) -> None:
    with open(os.path.join(ROOT, "tests", "test_mi.py")) as fh:
        n_tests = len(re.findall(r"^def test_", fh.read(), flags=re.M))
    src = glob.glob(os.path.join(ROOT, "src", "spinnet", "*.py"))
    loc = sum(sum(1 for line in open(f) if line.strip()) for f in src)
    n_api = len([x for x in sn.__all__ if not x.startswith("__")])
    with open(os.path.join(gen, "version.tex"), "w") as fh:
        fh.write("% AUTO-GENERATED by spinnet/benchmarks/make_paper_assets.py\n")
        fh.write(macro("SMversion", sn.__version__))
        fh.write(macro("SMntests", n_tests))
        fh.write(macro("SMloc", f"{loc:,}".replace(",", "\\,")))
        fh.write(macro("SMnmodules", len(src) - 1))   # minus __init__
        fh.write(macro("SMnapi", n_api))


def auto_ratios(scal):
    """auto time / faster of dense and network, per graph in the range where
    "auto" estimates (AUTO_DENSE_MIN_N < N <= AUTO_DENSE_MAX_N)."""
    E = importlib.import_module("spinnet.entropy")
    out = []
    for r in scal["records"]:
        if (r["mode"] != "edges" or "auto" not in r["times"]
                or not E.AUTO_DENSE_MIN_N < r["N"] <= E.AUTO_DENSE_MAX_N):
            continue
        best = min((r["times"][m] for m in ("dense", "network") if m in r["times"]),
                   default=None)
        if best:
            out.append((r["times"]["auto"] / best, r))
    return out


def write_numbers(gen: str, scal, scal_prof, orb, orb_prof) -> None:
    out = ["% AUTO-GENERATED by spinnet/benchmarks/make_paper_assets.py\n"]
    # Cross-validation numbers, recomputed here (seconds).
    K5 = nx.complete_graph(5)
    a, b = sn.mi_from_graph(K5), sn.mi_from_graph_symmetric(K5)
    out.append(macro("KfiveMI", f"{np.mean(list(a.values())):.6f}"))
    out.append(macro("KfivePlainVsSym", tex_num(max(abs(a[k] - b[k]) for k in a))))
    W = nx.circulant_graph(12, [1, 5])
    f1, f2 = sn.mi_from_graph(W, full=True), sn.mi_from_graph(W, full=True, dense_max_n=0)
    out.append(macro("WsixDenseVsNet", tex_num(max(abs(f1[k] - f2[k]) for k in f1))))

    if scal:
        env = scal["environment"]
        out.append(macro("BenchProfile", scal_prof))
        out.append(macro("BenchCPU", env.get("cpu", "?").replace("_", r"\_")))
        out.append(macro("BenchCores", env.get("cores")))
        out.append(macro("BenchMem", env.get("mem_gib")))
        out.append(macro("BenchPython", env.get("python")))
        out.append(macro("BenchQuimb", env["versions"].get("quimb")))
        out.append(macro("BenchDenseCap", scal["settings"]["dense_cap"]))
        st = scal["settings"]
        out.append(macro("BenchTimeout", f"{st.get('timeout') or st['budget']:.0f}"))
        out.append(macro("BenchMemLimit", st.get("mem_limit_gib") or "--"))
        out.append(macro("BenchWidthCap", st.get("width_cap") or "--"))
        E = importlib.import_module("spinnet.entropy")
        out.append(macro("AutoDenseMinN", E.AUTO_DENSE_MIN_N))
        out.append(macro("AutoDenseMaxN", E.AUTO_DENSE_MAX_N))
        ratios = auto_ratios(scal)
        if ratios:
            rs = [x for x, _ in ratios]
            out.append(macro("BenchAutoGraphs", len(rs)))
            out.append(macro("BenchAutoMedianRatio", f"{np.median(rs):.2f}"))
            out.append(macro("BenchAutoMaxRatio", f"{max(rs):.2f}"))
            out.append(macro("BenchAutoWithinTen", sum(x <= 1.1 for x in rs)))
            out.append(macro("BenchAutoWithinHalf", sum(x <= 1.5 for x in rs)))
        for fam, tag in (("W(n,2)", "W"), ("T(n,n)", "T"), ("random", "R")):
            recs = records(scal, fam)
            if not recs:
                continue
            for m, mtag in (("network+sym", "NetSym"), ("network", "Net"),
                            ("dense", "Dense")):
                xs, ys = curve(recs, m)
                if xs:
                    out.append(macro(f"Bench{tag}{mtag}MaxN", xs[-1]))
                    out.append(macro(f"Bench{tag}{mtag}MaxNTime", f"{ys[-1]:.2g}"))
            xd, _ = curve(recs, "dense")
            if xd:                      # network median where dense stops
                t = median_time(recs[xd[-1]], "network")
                out.append(macro(f"Bench{tag}NetAtDenseMaxNTime",
                                 f"{t:.2g}" if np.isfinite(t) else "--"))
            cross = crossing(recs)
            out.append(macro(f"Bench{tag}CrossN", cross if cross else "none"))
            out.append(macro(f"Bench{tag}Seeds", max(len(rs) for rs in recs.values())))
            # speed-up of the orbit reduction on the network path, largest common N
            common = [N for N, rs in recs.items()
                      if all("network" in r["times"] and "network+sym" in r["times"]
                             for r in rs)]
            if common:
                N = max(common)
                s = np.mean([r["times"]["network"] / r["times"]["network+sym"]
                             for r in recs[N]])
                out.append(macro(f"Bench{tag}SymSpeedup", f"{s:.0f}"))
                out.append(macro(f"Bench{tag}SymSpeedupN", N))
            wN = max(recs, key=lambda N: np.mean([r["width"] for r in recs[N]]))
            out.append(macro(f"Bench{tag}MaxWidth",
                             f"{np.mean([r['width'] for r in recs[wN]]):.0f}"))
            out.append(macro(f"Bench{tag}MaxWidthN", wN))
    if orb:
        rows = orb["rows"]
        last = rows[-1]
        out.append(macro("OrbProfile", orb_prof))
        out.append(macro("OrbNmax", last["N"]))
        out.append(macro("OrbNgraphs", f"{sum(r['n_graphs'] for r in rows):,}".replace(",", "\\,")))
        out.append(macro("OrbPairsPlain", f"{last['pairs_plain']:,}".replace(",", "\\,")))
        out.append(macro("OrbPairsSym", f"{last['pairs_sym']:,}".replace(",", "\\,")))
        out.append(macro("OrbPairsFactor", f"{last['pairs_plain'] / last['pairs_sym']:.2f}"))
        out.append(macro("OrbAsymFrac",
                         f"{100 * last['asymmetric'] / last['n_graphs']:.0f}"))
        out.append(macro("OrbNautySeconds", f"{last['nauty_seconds']:.1f}"))
    # Every macro the manuscript may use exists, even before the benchmark
    # that fills it has been run -- as a visible placeholder.
    have = {re.search(r"newcommand\{\\(\w+)\}", line).group(1)
            for line in out if "newcommand" in line}
    for name in ("BenchAutoGraphs", "BenchAutoMedianRatio", "BenchAutoMaxRatio",
                 "BenchAutoWithinTen", "BenchAutoWithinHalf"):
        if name not in have:
            out.append(macro(name, r"\TODO{run bench\_scaling}"))
    for tag in ("W", "T", "R"):
        for m in ("NetSym", "Net", "Dense"):
            for suffix in ("MaxN", "MaxNTime"):
                name = f"Bench{tag}{m}{suffix}"
                if name not in have:
                    out.append(macro(name, r"\TODO{run bench\_scaling}"))
        for name in (f"Bench{tag}SymSpeedup", f"Bench{tag}SymSpeedupN",
                     f"Bench{tag}MaxWidth", f"Bench{tag}CrossN", f"Bench{tag}Seeds",
                     f"Bench{tag}MaxWidthN", f"Bench{tag}NetAtDenseMaxNTime"):
            if name not in have:
                out.append(macro(name, r"\TODO{run bench\_scaling}"))
    with open(os.path.join(gen, "numbers.tex"), "w") as fh:
        fh.writelines(out)


def check_api_table(paper: str) -> None:
    """Warn about exported names that the paper's API appendix does not list."""
    path = os.path.join(paper, "sections", "appendix_api.tex")
    if not os.path.exists(path):
        return
    with open(path) as fh:
        listed = set(re.findall(r"\\code\{([^}]*)\}", fh.read()))
    listed = {x.replace("\\_", "_") for x in listed}
    missing = [x for x in sn.__all__ if not x.startswith("__") and x not in listed]
    if missing:
        print(f"WARNING: not in the API appendix: {', '.join(missing)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper", default=os.path.join(ROOT, "..", "CPC_spinnet"))
    args = ap.parse_args()
    figs = os.path.join(args.paper, "figures")
    gen = os.path.join(args.paper, "generated")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(gen, exist_ok=True)
    setup_mpl()

    scal_prof, scal = load("scaling")
    orb_prof, orb = load("orbits")
    if scal:
        fig_scaling(scal, os.path.join(figs, "fig_scaling.pdf"))
        fig_width(scal, os.path.join(figs, "fig_width.pdf"))
    if orb:
        fig_orbits(orb, os.path.join(figs, "fig_orbits.pdf"))
    write_version(gen)
    check_api_table(args.paper)
    write_numbers(gen, scal, scal_prof, orb, orb_prof)
    print(f"scaling: {scal_prof}, orbits: {orb_prof} -> {figs}, {gen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
