#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
"""Build and run the real test suite and write docs/site/data/status.json.

Usage: python3 scripts/write_status.py [build_dir]     (default: build)
The build directory must already be configured with CMake. Exit status is 0
when the file was written, even if tests failed: the page lists the failures.
"""
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "site" / "data" / "status.json"


def cache_value(cache, name):
    match = re.search(rf"^{name}:[A-Z]+=(.*)$", cache, re.MULTILINE)
    return match.group(1).strip() if match else ""


def main():
    build = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "build").resolve()
    cache_file = build / "CMakeCache.txt"
    if not cache_file.is_file():
        sys.exit(f"{build} is not a configured build directory")

    # Never leave an old result behind if this run does not finish.
    if OUTPUT.exists():
        OUTPUT.unlink()

    subprocess.run(["cmake", "--build", str(build), "--target", "test_all"],
                   check=True)

    env = {k: v for k, v in os.environ.items() if not k.startswith("GTEST_")}
    with tempfile.TemporaryDirectory() as tmp:
        report = pathlib.Path(tmp) / "report.json"
        run = subprocess.run(
            [str(build / "test_all"), f"--gtest_output=json:{report}"],
            cwd=build, env=env, stdout=subprocess.DEVNULL)
        if not report.is_file():
            sys.exit(f"test_all exited with {run.returncode} without a report")
        data = json.loads(report.read_text(encoding="utf-8"))

    failed, skipped, total = [], 0, 0
    for suite in data["testsuites"]:
        for test in suite["testsuite"]:
            total += 1
            if test.get("failures"):
                failed.append(f"{suite['name']}.{test['name']}")
            elif test.get("result") == "SKIPPED" or test.get("status") == "NOTRUN":
                skipped += 1
    if run.returncode != 0 and not failed:
        sys.exit(f"test_all exited with {run.returncode} but reported no failure")

    cache = cache_file.read_text(encoding="utf-8", errors="replace")
    compiler = cache_value(cache, "CMAKE_CXX_COMPILER")
    version = subprocess.run([compiler, "--version"], capture_output=True,
                             text=True, check=True).stdout.splitlines()[0]
    asan = cache_value(cache, "INDOCAL_COVERAGE_ASAN").upper() == "ON"

    status = {
        "total": total,
        "passed": total - len(failed) - skipped,
        "failed": len(failed),
        "skipped": skipped,
        "failed_tests": failed,
        "compiler": version,
        "build_type": cache_value(cache, "CMAKE_BUILD_TYPE") or "default",
        "coverage_asan": asan,
        "date": datetime.datetime.now(datetime.timezone.utc)
                .strftime("%Y-%m-%d %H:%M UTC"),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}: {status['passed']} passed, {status['failed']} failed, "
          f"{skipped} skipped, {total} total")


if __name__ == "__main__":
    main()
