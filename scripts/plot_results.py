#!/usr/bin/env python3
import argparse
import csv
import glob
import html
import math
from pathlib import Path


GRAPH_ORDER = ["kronecker_16", "kronecker_20", "web-Google", "soc-LiveJournal1"]
CONFIG_ORDER = [
    "cuda_naive",
    "split3_default",
    "split3_tuned",
    "split3_tuned_incoming_src_asc",
    "split3_tuned_indegree_desc",
    "split3_tuned_indegree_desc_incoming_src_asc",
]
CONFIG_LABELS = {
    "cuda_naive": "CUDA naive",
    "split3_default": "CUDA split3 default",
    "split3_tuned": "CUDA split3 tuned",
    "split3_tuned_incoming_src_asc": "Tuned + incoming sort",
    "split3_tuned_indegree_desc": "Tuned + indegree",
    "split3_tuned_indegree_desc_incoming_src_asc": "Tuned + indegree + incoming sort",
}
COLORS = ["#2563eb", "#059669", "#f97316", "#7c3aed", "#dc2626", "#0891b2"]


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def latest_cuda_matrix():
    candidates = glob.glob("results/raw/cuda_matrix_*.csv")
    if not candidates:
        raise FileNotFoundError("no results/raw/cuda_matrix_*.csv found")
    return max(candidates, key=lambda p: Path(p).stat().st_mtime)


def f(row, key, default=0.0):
    value = row.get(key, "")
    if value == "":
        return default
    return float(value)


def graph_sort_key(graph):
    try:
        return GRAPH_ORDER.index(graph)
    except ValueError:
        return len(GRAPH_ORDER), graph


def config_sort_key(row):
    key = row_variant(row)
    try:
        return CONFIG_ORDER.index(key)
    except ValueError:
        return len(CONFIG_ORDER), key, row["impl_label"], row["reorder"]


def row_variant(row):
    variant = row.get("variant", "")
    if variant:
        return variant
    if row["impl_label"] == "cuda_naive":
        return "cuda_naive"
    if row["impl_label"] == "cuda_split3" and row["reorder"] == "none":
        return "split3_default"
    if row["impl_label"] == "cuda_split3" and row["reorder"] == "indegree_desc":
        return "split3_tuned_indegree_desc"
    return f"{row['impl_label']}_{row['reorder']}"


def row_label(row):
    variant = row_variant(row)
    label = CONFIG_LABELS.get(variant)
    if label is not None:
        return label
    split_low = row.get("split_low", "")
    split_high = row.get("split_high", "")
    split = f" {split_low}/{split_high}" if split_low and split_high else ""
    return f"{row['impl_label']} {row['reorder']}{split}".strip()


def load_cpu_baselines(path):
    rows = read_rows(path)
    baselines = {
        "windows_serial": {},
        "windows_openmp_guided_16t": {},
        "linux_serial": {},
    }
    for row in rows:
        graph = row["graph"]
        role = row["baseline_role"]
        platform = row["platform"]
        impl = row["impl_label"]
        per_iter = f(row, "per_iter_ms")
        if role == "serial_reference" and platform == "windows" and impl == "cpu_serial":
            baselines["windows_serial"][graph] = per_iter
        elif role == "strong_cpu_baseline" and platform == "windows":
            baselines["windows_openmp_guided_16t"][graph] = per_iter
        elif role == "auxiliary_serial_reference" and platform == "linux" and impl == "cpu_serial":
            baselines["linux_serial"][graph] = per_iter
    return baselines


def build_summary(cpu_path, cuda_path):
    baselines = load_cpu_baselines(cpu_path)
    cuda_rows = sorted(read_rows(cuda_path), key=lambda r: (graph_sort_key(r["graph"]), config_sort_key(r)))
    naive_per_graph = {
        row["graph"]: f(row, "per_iter_ms")
        for row in cuda_rows
        if row_variant(row) == "cuda_naive"
    }
    split3_default_per_graph = {
        row["graph"]: f(row, "per_iter_ms")
        for row in cuda_rows
        if row_variant(row) == "split3_default"
    }
    split3_tuned_per_graph = {
        row["graph"]: f(row, "per_iter_ms")
        for row in cuda_rows
        if row_variant(row) == "split3_tuned"
    }

    summary = []
    for row in cuda_rows:
        graph = row["graph"]
        per_iter = f(row, "per_iter_ms")
        nnz = f(row, "nnz")
        e_low = f(row, "e_low")
        e_mid = f(row, "e_mid")
        e_high = f(row, "e_high")

        def speedup(baseline):
            return baseline / per_iter if baseline and per_iter else 0.0

        out = {
            "graph": graph,
            "config": row_label(row),
            "variant": row_variant(row),
            "impl_label": row["impl_label"],
            "reorder": row["reorder"],
            "split_low": row.get("split_low", "32"),
            "split_high": row.get("split_high", "256"),
            "n": row["n"],
            "nnz": row["nnz"],
            "iterations": row["iterations"],
            "total_ms": row["total_ms"],
            "per_iter_ms": row["per_iter_ms"],
            "mteps": row["mteps"],
            "ns_per_edge": row["ns_per_edge"],
            "h2d_ms": row["h2d_ms"],
            "d2h_ms": row["d2h_ms"],
            "update_ms": row["update_ms"],
            "dangling_reduce_ms": row["dangling_reduce_ms"],
            "residual_reduce_ms": row["residual_reduce_ms"],
            "rank_sum": row["rank_sum"],
            "min_rank": row["min_rank"],
            "n_dangling": row.get("n_dangling", ""),
            "n_low": row["n_low"],
            "n_mid": row["n_mid"],
            "n_high": row["n_high"],
            "e_low": row["e_low"],
            "e_mid": row["e_mid"],
            "e_high": row["e_high"],
            "low_edge_pct": f"{(e_low / nnz * 100.0) if nnz else 0.0:.4f}",
            "mid_edge_pct": f"{(e_mid / nnz * 100.0) if nnz else 0.0:.4f}",
            "high_edge_pct": f"{(e_high / nnz * 100.0) if nnz else 0.0:.4f}",
            "windows_serial_per_iter_ms": f"{baselines['windows_serial'].get(graph, 0.0):.4f}",
            "windows_openmp_guided_16t_per_iter_ms": f"{baselines['windows_openmp_guided_16t'].get(graph, 0.0):.4f}",
            "linux_serial_per_iter_ms": f"{baselines['linux_serial'].get(graph, 0.0):.4f}",
            "speedup_vs_windows_serial": f"{speedup(baselines['windows_serial'].get(graph, 0.0)):.4f}",
            "speedup_vs_windows_openmp_guided_16t": f"{speedup(baselines['windows_openmp_guided_16t'].get(graph, 0.0)):.4f}",
            "speedup_vs_linux_serial": f"{speedup(baselines['linux_serial'].get(graph, 0.0)):.4f}",
            "speedup_vs_cuda_naive": f"{speedup(naive_per_graph.get(graph, 0.0)):.4f}",
            "speedup_vs_cuda_split3_default": f"{speedup(split3_default_per_graph.get(graph, 0.0)):.4f}",
            "speedup_vs_cuda_split3_tuned": f"{speedup(split3_tuned_per_graph.get(graph, 0.0)):.4f}",
            "speedup_vs_cuda_split3_none": f"{speedup(split3_default_per_graph.get(graph, 0.0)):.4f}",
        }
        summary.append(out)
    return summary


def write_csv(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("no rows to write")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def nice_ceiling(value):
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    fraction = value / (10 ** exponent)
    if fraction <= 1:
        nice = 1
    elif fraction <= 2:
        nice = 2
    elif fraction <= 5:
        nice = 5
    else:
        nice = 10
    return nice * (10 ** exponent)


def svg_text(x, y, text, size=13, anchor="middle", weight="400", color="#111827", rotate=None):
    transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'fill="{color}"{transform}>{html.escape(str(text))}</text>'
    )


def grouped_bar_svg(title, y_label, categories, series_labels, data, out_path, value_fmt="{:.1f}", ref_line=None):
    width, height = 1120, 600
    left, right, top, bottom = 86, 34, 64, 154
    chart_w = width - left - right
    chart_h = height - top - bottom
    max_value = max(max(values) for values in data.values())
    if ref_line is not None:
        max_value = max(max_value, ref_line)
    y_max = nice_ceiling(max_value * 1.15)
    group_w = chart_w / len(categories)
    bar_w = min(44, group_w / (len(series_labels) + 1.4))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(width / 2, 30, title, size=20, weight="700"),
        svg_text(24, top + chart_h / 2, y_label, size=13, rotate=-90),
    ]

    for tick in range(6):
        value = y_max * tick / 5
        y = top + chart_h - (value / y_max) * chart_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(svg_text(left - 10, y + 4, f"{value:.1f}", size=11, anchor="end", color="#4b5563"))

    if ref_line is not None:
        y = top + chart_h - (ref_line / y_max) * chart_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#111827" stroke-width="1.5" stroke-dasharray="5 5"/>')
        lines.append(svg_text(left + chart_w - 2, y - 6, f"reference {ref_line:g}", size=11, anchor="end", color="#111827"))

    for i, category in enumerate(categories):
        center = left + group_w * i + group_w / 2
        start_x = center - (len(series_labels) * bar_w) / 2
        for j, label in enumerate(series_labels):
            value = data[label][i]
            x = start_x + j * bar_w
            bar_h = (value / y_max) * chart_h if y_max else 0
            y = top + chart_h - bar_h
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 3:.1f}" height="{bar_h:.1f}" fill="{COLORS[j % len(COLORS)]}" rx="2"/>')
            if bar_h > 18:
                lines.append(svg_text(x + (bar_w - 3) / 2, y - 5, value_fmt.format(value), size=10, color="#374151"))
        lines.append(svg_text(center, top + chart_h + 24, category, size=12))

    legend_x = left
    legend_y = height - 68
    for j, label in enumerate(series_labels):
        col = j % 3
        row = j // 3
        x = legend_x + col * 330
        y = legend_y + row * 24
        lines.append(f'<rect x="{x}" y="{y - 11}" width="14" height="14" fill="{COLORS[j % len(COLORS)]}" rx="2"/>')
        lines.append(svg_text(x + 20, y, label, size=12, anchor="start"))

    lines.append("</svg>")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def stacked_bar_svg(title, categories, series_labels, percentages, out_path):
    width, height = 980, 520
    left, right, top, bottom = 86, 36, 64, 118
    chart_w = width - left - right
    chart_h = height - top - bottom
    group_w = chart_w / len(categories)
    bar_w = min(96, group_w * 0.52)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(width / 2, 30, title, size=20, weight="700"),
        svg_text(24, top + chart_h / 2, "Edge share (%)", size=13, rotate=-90),
    ]
    for tick in range(6):
        value = tick * 20
        y = top + chart_h - (value / 100.0) * chart_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(svg_text(left - 10, y + 4, f"{value}", size=11, anchor="end", color="#4b5563"))

    for i, category in enumerate(categories):
        x = left + group_w * i + (group_w - bar_w) / 2
        y_cursor = top + chart_h
        for j, label in enumerate(series_labels):
            pct = percentages[label][i]
            bar_h = (pct / 100.0) * chart_h
            y_cursor -= bar_h
            lines.append(f'<rect x="{x:.1f}" y="{y_cursor:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{COLORS[j % len(COLORS)]}" rx="2"/>')
            if bar_h > 18:
                lines.append(svg_text(x + bar_w / 2, y_cursor + bar_h / 2 + 4, f"{pct:.0f}%", size=11, color="#ffffff"))
        lines.append(svg_text(x + bar_w / 2, top + chart_h + 24, category, size=12))

    legend_x = left
    legend_y = height - 42
    for j, label in enumerate(series_labels):
        x = legend_x + j * 205
        lines.append(f'<rect x="{x}" y="{legend_y - 11}" width="14" height="14" fill="{COLORS[j % len(COLORS)]}" rx="2"/>')
        lines.append(svg_text(x + 20, legend_y, label, size=12, anchor="start"))

    lines.append("</svg>")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def make_figures(summary_rows, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    categories = [g for g in GRAPH_ORDER if any(row["graph"] == g for row in summary_rows)]
    variants = [
        variant for variant in CONFIG_ORDER
        if any(row.get("variant", "") == variant for row in summary_rows)
    ]
    for row in summary_rows:
        variant = row.get("variant", "")
        if variant and variant not in variants:
            variants.append(variant)
    series = [CONFIG_LABELS.get(variant, variant) for variant in variants]

    def value_by(label, graph, field):
        for row in summary_rows:
            if row["config"] == label and row["graph"] == graph:
                return float(row[field])
        return 0.0

    def value_by_variant(variant, graph, field):
        for row in summary_rows:
            if row.get("variant", "") == variant and row["graph"] == graph:
                return float(row[field])
        return 0.0

    def rows_for_variant(variant):
        return [row for row in summary_rows if row.get("variant", "") == variant]

    speedup_data = {
        label: [value_by(label, graph, "speedup_vs_windows_serial") for graph in categories]
        for label in series
    }
    grouped_bar_svg(
        "CUDA PageRank speedup vs Windows CPU serial",
        "Speedup (x)",
        categories,
        series,
        speedup_data,
        fig_dir / "speedup_vs_cpu_serial.svg",
        value_fmt="{:.1f}",
    )

    ns_data = {
        label: [value_by(label, graph, "ns_per_edge") for graph in categories]
        for label in series
    }
    grouped_bar_svg(
        "PageRank time per edge",
        "ns / edge",
        categories,
        series,
        ns_data,
        fig_dir / "ns_per_edge.svg",
        value_fmt="{:.2f}",
    )

    if rows_for_variant("split3_default") and rows_for_variant("split3_tuned"):
        tuned_data = {
            "tuned / default": [
                (value_by_variant("split3_tuned", graph, "per_iter_ms") /
                 value_by_variant("split3_default", graph, "per_iter_ms"))
                if value_by_variant("split3_default", graph, "per_iter_ms") else 0.0
                for graph in categories
            ]
        }
        grouped_bar_svg(
            "Tuned split3 vs default split3",
            "Time ratio (lower is better)",
            categories,
            ["tuned / default"],
            tuned_data,
            fig_dir / "tuned_split3_effect.svg",
            value_fmt="{:.2f}",
            ref_line=1.0,
        )

    base_variant = "split3_tuned" if rows_for_variant("split3_tuned") else "split3_default"
    reorder_variants = [
        ("incoming sort / tuned", "split3_tuned_incoming_src_asc"),
        ("indegree / tuned", "split3_tuned_indegree_desc"),
        ("combined / tuned", "split3_tuned_indegree_desc_incoming_src_asc"),
    ]
    reorder_labels = [label for label, variant in reorder_variants if rows_for_variant(variant)]
    if reorder_labels:
        reorder_data = {}
        for label, variant in reorder_variants:
            if not rows_for_variant(variant):
                continue
            reorder_data[label] = [
                (value_by_variant(variant, graph, "per_iter_ms") /
                 value_by_variant(base_variant, graph, "per_iter_ms"))
                if value_by_variant(base_variant, graph, "per_iter_ms") else 0.0
                for graph in categories
            ]
        grouped_bar_svg(
            "Reorder and locality ablation on tuned split3",
            "Time ratio (lower is better)",
            categories,
            reorder_labels,
            reorder_data,
            fig_dir / "reorder_effect.svg",
            value_fmt="{:.2f}",
            ref_line=1.0,
        )

    bucket_variant = "split3_tuned" if rows_for_variant("split3_tuned") else "split3_default"
    split3_rows = rows_for_variant(bucket_variant)
    if split3_rows:
        def bucket_value(graph, field):
            for row in split3_rows:
                if row["graph"] == graph:
                    return float(row[field])
            return 0.0

        pct_data = {
            "low edges": [bucket_value(graph, "low_edge_pct") for graph in categories],
            "mid edges": [bucket_value(graph, "mid_edge_pct") for graph in categories],
            "high edges": [bucket_value(graph, "high_edge_pct") for graph in categories],
        }
        stacked_bar_svg(
            "Degree bucket edge distribution",
            categories,
            ["low edges", "mid edges", "high edges"],
            pct_data,
            fig_dir / "bucket_edge_distribution.svg",
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Build Lab3 PageRank summary CSV and SVG figures.")
    parser.add_argument("--cpu", default="results/lab2_cpu_baselines.csv")
    parser.add_argument("--cuda", default=None, help="CUDA matrix CSV. Defaults to latest results/raw/cuda_matrix_*.csv")
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--fig-dir", default="results/figures")
    return parser.parse_args()


def main():
    args = parse_args()
    cuda_path = args.cuda or latest_cuda_matrix()
    summary = build_summary(args.cpu, cuda_path)
    write_csv(summary, args.summary)
    make_figures(summary, args.fig_dir)
    print(f"summary: {args.summary}")
    print(f"cuda input: {cuda_path}")
    print(f"figures: {args.fig_dir}")


if __name__ == "__main__":
    main()
