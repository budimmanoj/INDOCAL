#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
"""Plot CG vs Jacobi-PCG residual histories on a log scale.

Usage: python3 scripts/plot_convergence.py history.csv out.png
Reads the CSV written by ./convergence_history history.csv
"""
import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot residual histories.")
    parser.add_argument("csv", help="CSV written by convergence_history")
    parser.add_argument("png", help="output image")
    args = parser.parse_args()

    data = defaultdict(lambda: ([], []))
    with open(args.csv, newline="") as f:
        for row in csv.DictReader(f):
            xs, ys = data[row["method"]]
            xs.append(int(row["iteration"]))
            ys.append(float(row["relative_residual"]))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method, label in (("CG", "CG"), ("PCG", "Jacobi-PCG")):
        xs, ys = data[method]
        ax.plot(xs, ys, linewidth=1.2, label=f"{label} ({xs[-1]} iterations)")
    ax.axhline(1e-10, color="gray", linestyle="--", linewidth=1,
               label="tolerance 1e-10")
    ax.set_yscale("log")
    ax.set_xlabel("iteration k")
    ax.set_ylabel("relative residual ||r_k|| / ||b||")
    ax.set_title("Badly scaled 2-D Poisson, sparse CSR, n = 900", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.png, dpi=150)
    print("wrote", args.png)


if __name__ == "__main__":
    main()
