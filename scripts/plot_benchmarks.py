#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
"""Plot benchmark_solvers CSV output (time and iteration counts).

Usage: python3 scripts/plot_benchmarks.py results.csv [out_prefix]
Reads the CSV produced by
    ./benchmark_solvers --benchmark_out=results.csv --benchmark_out_format=csv
(uses medians and stddev error bars if the CSV has repetitions)
and writes <out_prefix>_time.png and <out_prefix>_iters.png.
"""
import argparse
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILIES = {0: "diag. dominant (well conditioned)", 1: "badly scaled (Jacobi-friendly)"}


def load(path):
    # Google Benchmark writes some context lines before the CSV header.
    with open(path, newline="") as f:
        lines = f.read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("name,"))
    rows = list(csv.DictReader(lines[start:]))
    # With --benchmark_repetitions the CSV holds one row per repetition plus
    # <name>_mean / _median / _stddev / _cv rows. Prefer the median (and use
    # the stddev as error bar); otherwise use the single measured row.
    plain, median, stddev = {}, {}, {}
    for r in rows:
        name = r["name"]
        suffix = next((x for x in ("_median", "_stddev", "_mean", "_cv")
                       if name.endswith(x)), None)
        base = name[: -len(suffix)] if suffix else name
        algo, fam, n = base.split("/")[0].replace("BM_", ""), int(base.split("/")[1]), int(base.split("/")[2])
        key = (algo, fam, n)
        if suffix == "_median":
            median[key] = r
        elif suffix == "_stddev":
            stddev[key] = r
        elif suffix is None:
            plain[key] = r
    data = defaultdict(dict)  # (algo, family) -> {n: (row, stddev_row|None)}
    for key in set(plain) | set(median):
        algo, fam, n = key
        data[(algo, fam)][n] = (median.get(key, plain.get(key)), stddev.get(key))
    return data


SPARSE_FAMILIES = {2: "2-D Poisson (sparse CSR)", 3: "badly scaled 2-D Poisson"}


def plot_sparse(data, prefix):
    """Sparse CG/PCG vs dense CG on the same 2-D Poisson systems."""
    if not any(k[0].startswith("Sparse") for k in data):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for fam, ax in zip(sorted(SPARSE_FAMILIES), axes):
        for algo, style, label in (("DenseCG2D", "o--", "dense CG"),
                                   ("SparseCG", "s-", "sparse CG"),
                                   ("SparsePCG", "^-", "sparse PCG")):
            pts = data.get((algo, fam))
            if not pts:
                continue
            ns = sorted(pts)
            ys = [float(pts[n][0]["real_time"]) for n in ns]
            errs = [float(pts[n][1]["real_time"]) if pts[n][1] else 0.0 for n in ns]
            ax.errorbar(ns, ys, yerr=errs, fmt=style, capsize=3, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("unknowns n (= m^2 grid points)")
        ax.set_title(SPARSE_FAMILIES[fam], fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("time per solve [ms]")
    axes[0].legend()
    fig.tight_layout()
    out = f"{prefix}_sparse.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot benchmark_solvers CSV output as PNG graphs.",
        epilog="Dense results produce <prefix>_time.png and <prefix>_iters.png; "
               "sparse results produce <prefix>_sparse.png.")
    parser.add_argument("csv", help="CSV written with --benchmark_out_format=csv")
    parser.add_argument("prefix", nargs="?", default="benchmark",
                        help="output path prefix (default: %(default)s)")
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    prefix = args.prefix
    try:
        data = load(args.csv)
    except OSError as e:
        parser.error(f"cannot read '{args.csv}': {e.strerror}")
    except (StopIteration, ValueError, KeyError, IndexError, csv.Error):
        parser.error(f"'{args.csv}' is not a benchmark_solvers CSV file")
    plot_sparse(data, prefix)
    if not any(k[0] in ("LU", "CG", "PCG") for k in data):
        return
    for metric, ylabel, suffix, logy in (
        ("real_time", "time per solve [ms]", "time", True),
        ("iters", "iterations", "iters", True),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for fam, ax in zip(sorted(FAMILIES), axes):
            for algo, style in (("LU", "o-"), ("CG", "s-"), ("PCG", "^-")):
                pts = data.get((algo, fam))
                if not pts or (metric == "iters" and algo == "LU"):
                    continue
                ns = sorted(pts)
                ys = [float(pts[n][0][metric]) for n in ns]
                errs = [float(pts[n][1][metric]) if pts[n][1] else 0.0 for n in ns]
                if any(errs) and metric == "real_time":
                    ax.errorbar(ns, ys, yerr=errs, fmt=style, capsize=3, label=algo)
                else:
                    ax.plot(ns, ys, style, label=algo)
            ax.set_xscale("log")
            ax.set_yscale("log" if logy else "linear")
            ax.set_xlabel("matrix size n")
            ax.set_title(FAMILIES[fam], fontsize=10)
            ax.grid(True, which="both", alpha=0.3)
        axes[0].set_ylabel(ylabel)
        axes[0].legend()
        fig.tight_layout()
        out = f"{prefix}_{suffix}.png"
        fig.savefig(out, dpi=150)
        print("wrote", out)


if __name__ == "__main__":
    main()
