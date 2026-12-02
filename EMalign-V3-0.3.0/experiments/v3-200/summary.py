"""Print per-case medians and peak memory for a complete benchmark run."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing raw/*.json")
    trials = {}
    for path in (parser.parse_args().run / "raw").glob("*.json"):
        row = json.loads(path.read_text())
        key = row["case"], row["backend"], row["repeat"]
        if key in trials:
            parser.error(f"Duplicate measurement for {key}")
        trials[key] = row
    cases = [f"EMD-{entry}-{pose}" for entry in ("37679", "75687")
             for pose in ("identity", "small", "large")]
    keys = {(c, arm, i) for c in cases for arm in ("cpu", "gpu") for i in (1, 2, 3)}
    if set(trials) != keys:
        parser.error("Expected three CPU and three GPU measurements for each of the six cases.")
    writer = csv.writer(sys.stdout)
    writer.writerow(["case", "backend", "median_total_s", "peak_ram_GiB", "peak_vram_GiB",
                     "median_pre_RMSD_A", "median_post_RMSD_A", "median_post_strict_RMSD_A"])
    for case in cases:
        for arm in ("cpu", "gpu"):
            rows = [trials[case, arm, i] for i in (1, 2, 3)]
            writer.writerow([case, arm, median(r["total_s"] for r in rows),
                             max(r["ram_gib"] for r in rows), max(r["vram_gib"] for r in rows),
                             median(r["pre"]["rmsd_A"] for r in rows),
                             median(r["post"]["rmsd_A"] for r in rows),
                             median(r["post"]["strict_rmsd_A"] for r in rows)])


if __name__ == "__main__":
    main()
