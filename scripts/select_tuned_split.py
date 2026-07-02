#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


REPRESENTATIVE_GRAPHS = ("web-Google", "soc-LiveJournal1")


def f(row, key):
    return float(row[key])


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def choose_split(rows, default_low, default_high):
    default = {}
    candidates = defaultdict(dict)

    for row in rows:
        graph = row["graph"]
        if graph not in REPRESENTATIVE_GRAPHS:
            continue
        low = int(row["split_low"])
        high = int(row["split_high"])
        per_iter = f(row, "per_iter_ms")
        if low == default_low and high == default_high:
            default[graph] = per_iter
        candidates[(low, high)][graph] = per_iter

    missing = [graph for graph in REPRESENTATIVE_GRAPHS if graph not in default]
    if missing:
        raise ValueError(f"default split rows missing for: {', '.join(missing)}")

    best = None
    for (low, high), by_graph in candidates.items():
        if any(graph not in by_graph for graph in REPRESENTATIVE_GRAPHS):
            continue
        speedups = [
            default[graph] / by_graph[graph]
            for graph in REPRESENTATIVE_GRAPHS
        ]
        geo = math.prod(speedups) ** (1.0 / len(speedups))
        soc_speedup = default["soc-LiveJournal1"] / by_graph["soc-LiveJournal1"]
        candidate = (geo, soc_speedup, -abs(low - default_low), -abs(high - default_high), low, high)
        if best is None or candidate > best:
            best = candidate

    if best is None:
        raise ValueError("no complete split candidates found")

    geo, soc_speedup, _, _, low, high = best
    return low, high, geo, soc_speedup


def parse_args():
    parser = argparse.ArgumentParser(description="Select a global tuned split threshold from sweep CSV.")
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--default-low", type=int, default=32)
    parser.add_argument("--default-high", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    low, high, geo, soc_speedup = choose_split(
        read_rows(args.sweep),
        args.default_low,
        args.default_high,
    )
    print(f"{low} {high} {geo:.6f} {soc_speedup:.6f}")


if __name__ == "__main__":
    main()
