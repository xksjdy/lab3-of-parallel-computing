#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


METRIC_COLUMNS = {
    "Duration": "duration_ns",
    "Memory Throughput": "memory_throughput_pct",
    "DRAM Throughput": "dram_throughput_pct",
    "L1/TEX Cache Throughput": "l1_tex_throughput_pct",
    "L2 Cache Throughput": "l2_throughput_pct",
    "Compute (SM) Throughput": "compute_sm_throughput_pct",
    "Block Size": "block_size",
    "Grid Size": "grid_size",
    "Threads": "threads",
    "Registers Per Thread": "registers_per_thread",
    "Waves Per SM": "waves_per_sm",
    "Theoretical Occupancy": "theoretical_occupancy_pct",
    "Achieved Occupancy": "achieved_occupancy_pct",
    "Achieved Active Warps Per SM": "achieved_active_warps_per_sm",
    "L2 Hit Rate": "l2_hit_rate_pct",
    "Global Load Efficiency": "global_load_efficiency_pct",
    "Stall Long Scoreboard": "warp_stall_long_scoreboard_pct",
    "Stall Memory Dependency": "warp_stall_memory_dependency_pct",
}

OUTPUT_COLUMNS = [
    "graph",
    "variant",
    "impl",
    "reorder",
    "split_low",
    "split_high",
    "profile_set",
    "kernel",
    "launch_id",
    "duration_ns",
    "memory_throughput_pct",
    "dram_throughput_pct",
    "l1_tex_throughput_pct",
    "l2_throughput_pct",
    "compute_sm_throughput_pct",
    "l2_hit_rate_pct",
    "global_load_efficiency_pct",
    "warp_stall_long_scoreboard_pct",
    "warp_stall_memory_dependency_pct",
    "block_size",
    "grid_size",
    "threads",
    "registers_per_thread",
    "waves_per_sm",
    "theoretical_occupancy_pct",
    "achieved_occupancy_pct",
    "achieved_active_warps_per_sm",
    "log_file",
]

LONG_COLUMNS = [
    "graph",
    "variant",
    "impl",
    "reorder",
    "split_low",
    "split_high",
    "profile_set",
    "kernel",
    "launch_id",
    "section_name",
    "metric_name",
    "metric_unit",
    "metric_value",
    "log_file",
]


def kernel_short_name(kernel_name):
    match = re.search(r"::([^(:]+)\(", kernel_name)
    if match:
        return match.group(1)
    return kernel_name


def attempt_value(attempt, key, default=""):
    return attempt[key] if key in attempt and attempt[key] != "" else default


def classify_metric(metric_name, metric_unit):
    if metric_name == "Memory Throughput" and metric_unit != "%":
        return None
    direct = METRIC_COLUMNS.get(metric_name)
    if direct is not None:
        return direct
    lowered = metric_name.lower()
    if "l2" in lowered and "hit" in lowered and "rate" in lowered:
        return "l2_hit_rate_pct"
    if "global" in lowered and "load" in lowered and "efficiency" in lowered:
        return "global_load_efficiency_pct"
    if "stall" in lowered and "long scoreboard" in lowered:
        return "warp_stall_long_scoreboard_pct"
    if "stall" in lowered and "memory" in lowered and "dependency" in lowered:
        return "warp_stall_memory_dependency_pct"
    return None


def extract_metric_rows(log_file):
    rows = []
    header = None
    with Path(log_file).open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if row[0] == "ID":
                header = {name: idx for idx, name in enumerate(row)}
                continue
            if header is None or not row[0].isdigit():
                continue
            required = [
                header["ID"],
                header["Kernel Name"],
                header["Section Name"],
                header["Metric Name"],
                header["Metric Unit"],
                header["Metric Value"],
            ]
            if len(row) <= max(required):
                continue

            rows.append({
                "launch_id": row[header["ID"]],
                "kernel": kernel_short_name(row[header["Kernel Name"]]),
                "section_name": row[header["Section Name"]],
                "metric_name": row[header["Metric Name"]],
                "metric_unit": row[header["Metric Unit"]],
                "metric_value": row[header["Metric Value"]],
            })
    return rows


def build_metrics(attempts_path):
    metrics = []
    long_rows = []
    with Path(attempts_path).open(newline="", encoding="utf-8") as f:
        for attempt in csv.DictReader(f):
            if attempt["ncu_status"] != "ok":
                continue

            grouped = {}
            for metric in extract_metric_rows(attempt["log_file"]):
                long_row = {col: "" for col in LONG_COLUMNS}
                long_row.update({
                    "graph": attempt["graph"],
                    "variant": attempt_value(attempt, "variant", ""),
                    "impl": attempt["impl"],
                    "reorder": attempt["reorder"],
                    "split_low": attempt_value(attempt, "split_low", ""),
                    "split_high": attempt_value(attempt, "split_high", ""),
                    "profile_set": attempt_value(attempt, "profile_set", ""),
                    "kernel": metric["kernel"],
                    "launch_id": metric["launch_id"],
                    "section_name": metric["section_name"],
                    "metric_name": metric["metric_name"],
                    "metric_unit": metric["metric_unit"],
                    "metric_value": metric["metric_value"],
                    "log_file": attempt["log_file"],
                })
                long_rows.append(long_row)

                metric_col = classify_metric(metric["metric_name"], metric["metric_unit"])
                if metric_col is None:
                    continue

                key = (metric["launch_id"], metric["kernel"])
                if key not in grouped:
                    grouped[key] = {
                        "graph": attempt["graph"],
                        "variant": attempt_value(attempt, "variant", ""),
                        "impl": attempt["impl"],
                        "reorder": attempt["reorder"],
                        "split_low": attempt_value(attempt, "split_low", ""),
                        "split_high": attempt_value(attempt, "split_high", ""),
                        "profile_set": attempt_value(attempt, "profile_set", ""),
                        "kernel": metric["kernel"],
                        "launch_id": metric["launch_id"],
                        "log_file": attempt["log_file"],
                    }
                grouped[key][metric_col] = metric["metric_value"]

            for key in sorted(grouped, key=lambda item: int(item[0])):
                row = {col: "" for col in OUTPUT_COLUMNS}
                row.update(grouped[key])
                metrics.append(row)
    return metrics, long_rows


def write_csv(rows, path, fieldnames):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract selected Nsight Compute CSV metrics.")
    parser.add_argument("--attempts", default="results/nsight_profile_attempts.csv")
    parser.add_argument("--out", default="results/nsight_profile_metrics.csv")
    parser.add_argument("--long-out", default="results/nsight_profile_metrics_long.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    rows, long_rows = build_metrics(args.attempts)
    write_csv(rows, args.out, OUTPUT_COLUMNS)
    write_csv(long_rows, args.long_out, LONG_COLUMNS)
    print(f"metrics: {args.out}")
    print(f"rows: {len(rows)}")
    print(f"long metrics: {args.long_out}")
    print(f"long rows: {len(long_rows)}")


if __name__ == "__main__":
    main()
