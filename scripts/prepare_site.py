#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
"""Copy the benchmark CSVs and PNGs from results/ into docs/site/.

GitHub Pages publishes only the site folder, so the page loads these copies.
Usage: python3 scripts/prepare_site.py
"""
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    results, site = ROOT / "results", ROOT / "docs" / "site"
    for pattern, folder in (("*.csv", "data"), ("*.png", "img")):
        files = sorted(results.glob(pattern))
        if not files:
            raise SystemExit(f"no {pattern} files in {results}")
        (site / folder).mkdir(parents=True, exist_ok=True)
        for source in files:
            shutil.copyfile(source, site / folder / source.name)
            print(f"copied {source.name} -> docs/site/{folder}/")


if __name__ == "__main__":
    main()
