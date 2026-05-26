from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


NAVY = "#001233"
BLUE = "#023e7d"
MID_BLUE = "#0353a4"
SKY = "#5BA8D5"
SLATE = "#33415c"
MUTED = "#5c677d"
GRID = "#C8D1DD"
PAPER = "#F0F4F8"
HEATMAP = LinearSegmentedColormap.from_list(
    "article_blues",
    ["#EEF2F9", "#5BA8D5", "#0353a4", "#001845"],
)


def _style_axes(axis: plt.Axes) -> None:
    axis.set_facecolor("#ffffff")
    axis.grid(True, color=GRID, linewidth=0.8, alpha=0.55)
    axis.set_axisbelow(True)
    axis.tick_params(colors=SLATE)
    axis.xaxis.label.set_color(NAVY)
    axis.yaxis.label.set_color(NAVY)
    axis.title.set_color(NAVY)
    for spine in axis.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _int(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def _ok_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if row.get("ok") == "True"]


def plot_uniform_throughput(rows: list[dict[str, str]], out_dir: Path) -> None:
    by_concurrency: dict[int, list[tuple[int, float]]] = {}
    for row in _ok_rows(rows):
        concurrency = _int(row, "concurrency")
        by_concurrency.setdefault(concurrency, []).append(
            (_int(row, "adapter_count"), _float(row, "throughput_tps"))
        )

    fig, axis = plt.subplots(figsize=(8, 5), facecolor="white")
    colors = {1: SKY, 8: MID_BLUE, 32: NAVY}
    for concurrency, points in sorted(by_concurrency.items()):
        points.sort()
        axis.plot(
            [point[0] for point in points],
            [point[1] for point in points],
            marker="o",
            color=colors.get(concurrency, BLUE),
            linewidth=2.4,
            label=f"concurrency {concurrency}",
        )
    axis.set_xscale("log")
    axis.set_xlabel("Adapters loaded")
    axis.set_ylabel("Throughput (tokens/sec)")
    axis.set_title("Uniform traffic throughput")
    _style_axes(axis)
    axis.legend(frameon=False, labelcolor=SLATE)
    fig.tight_layout()
    fig.savefig(out_dir / "uniform_throughput.png", dpi=180)
    plt.close(fig)


def plot_uniform_vs_zipf(
    uniform_rows: list[dict[str, str]], zipf_rows: list[dict[str, str]], out_dir: Path
) -> None:
    uniform = {
        _int(row, "adapter_count"): _float(row, "throughput_tps")
        for row in _ok_rows(uniform_rows)
        if _int(row, "concurrency") == 32
    }
    zipf = {
        _int(row, "adapter_count"): _float(row, "throughput_tps")
        for row in _ok_rows(zipf_rows)
    }
    adapter_counts = sorted(set(uniform) & set(zipf))

    fig, axis = plt.subplots(figsize=(8, 5), facecolor="white")
    axis.plot(
        adapter_counts,
        [uniform[count] for count in adapter_counts],
        marker="o",
        color=MUTED,
        linewidth=2.4,
        label="uniform",
    )
    axis.plot(
        adapter_counts,
        [zipf[count] for count in adapter_counts],
        marker="o",
        color=BLUE,
        linewidth=2.4,
        label="skewed",
    )
    axis.set_xscale("log")
    axis.set_xlabel("Adapters loaded")
    axis.set_ylabel("Throughput (tokens/sec)")
    axis.set_title("Traffic shape changes throughput")
    _style_axes(axis)
    axis.legend(frameon=False, labelcolor=SLATE)
    fig.tight_layout()
    fig.savefig(out_dir / "uniform_vs_skewed.png", dpi=180)
    plt.close(fig)


def _matrix(
    rows: list[dict[str, str]], value_key: str
) -> tuple[list[int], list[int], list[list[float]]]:
    ok = _ok_rows(rows)
    adapter_counts = sorted({_int(row, "adapter_count") for row in ok})
    max_loras_values = sorted({_int(row, "max_loras") for row in ok})
    values: dict[tuple[int, int], float] = {
        (_int(row, "adapter_count"), _int(row, "max_loras")): _float(row, value_key)
        for row in ok
    }
    data = [
        [values[(adapter_count, max_loras)] for max_loras in max_loras_values]
        for adapter_count in adapter_counts
    ]
    return adapter_counts, max_loras_values, data


def plot_heatmap(rows: list[dict[str, str]], value_key: str, title: str, filename: str, out_dir: Path) -> None:
    adapter_counts, max_loras_values, data = _matrix(rows, value_key)
    fig, axis = plt.subplots(figsize=(8, 5), facecolor="white")
    image = axis.imshow(data, aspect="auto", cmap=HEATMAP)
    axis.set_xticks(range(len(max_loras_values)), labels=max_loras_values)
    axis.set_yticks(range(len(adapter_counts)), labels=adapter_counts)
    axis.set_xlabel("max_loras")
    axis.set_ylabel("Adapters loaded")
    axis.set_title(title)
    _style_axes(axis)
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.outline.set_edgecolor(GRID)
    colorbar.ax.tick_params(colors=SLATE)
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=180)
    plt.close(fig)


def plot_memory(rows: list[dict[str, str]], out_dir: Path) -> None:
    by_adapter_count: dict[int, tuple[float, float]] = {}
    for row in _ok_rows(rows):
        adapter_count = _int(row, "adapter_count")
        if adapter_count not in {1, 16, 64, 256, 1000}:
            continue
        gpu_delta = _float(row, "load_delta_gb")
        rss_delta = _float(row, "process_rss_load_delta_gb")
        by_adapter_count.setdefault(adapter_count, (gpu_delta, rss_delta))
    points = [(count, *values) for count, values in sorted(by_adapter_count.items())]

    fig, axis = plt.subplots(figsize=(8, 5), facecolor="white")
    axis.plot(
        [point[0] for point in points],
        [point[1] for point in points],
        marker="o",
        color=SKY,
        linewidth=2.4,
        label="GPU memory",
    )
    axis.plot(
        [point[0] for point in points],
        [point[2] for point in points],
        marker="o",
        color=NAVY,
        linewidth=2.4,
        label="process memory",
    )
    axis.set_xscale("log")
    axis.set_xlabel("Adapters loaded")
    axis.set_ylabel("Memory added after adapter load (GB)")
    axis.set_title("Adapter inventory is mostly host memory")
    _style_axes(axis)
    axis.legend(frameon=False, labelcolor=SLATE)
    fig.tight_layout()
    fig.savefig(out_dir / "memory_scaling.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from benchmark summary CSVs.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    phase2 = _read_csv(args.results / "uniform_throughput_summary.csv")
    phase3 = _read_csv(args.results / "skewed_throughput_summary.csv")
    phase4 = _read_csv(args.results / "max_loras_sweep_summary.csv")
    memory = _read_csv(args.results / "memory_decomposition_h100_summary.csv")

    plot_uniform_throughput(phase2, args.out)
    plot_uniform_vs_zipf(phase2, phase3, args.out)
    plot_heatmap(phase4, "throughput_tps", "Throughput by max_loras", "max_loras_throughput.png", args.out)
    plot_heatmap(phase4, "ttft_p99_ms", "p99 time to first token by max_loras", "max_loras_ttft.png", args.out)
    plot_memory(memory, args.out)

    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
