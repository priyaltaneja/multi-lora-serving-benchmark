from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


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

    plt.figure(figsize=(8, 5))
    for concurrency, points in sorted(by_concurrency.items()):
        points.sort()
        plt.plot(
            [point[0] for point in points],
            [point[1] for point in points],
            marker="o",
            label=f"concurrency {concurrency}",
        )
    plt.xscale("log")
    plt.xlabel("Adapters loaded")
    plt.ylabel("Throughput (tokens/sec)")
    plt.title("Uniform traffic throughput")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "uniform_throughput.png", dpi=180)
    plt.close()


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

    plt.figure(figsize=(8, 5))
    plt.plot(adapter_counts, [uniform[count] for count in adapter_counts], marker="o", label="uniform")
    plt.plot(adapter_counts, [zipf[count] for count in adapter_counts], marker="o", label="skewed")
    plt.xscale("log")
    plt.xlabel("Adapters loaded")
    plt.ylabel("Throughput (tokens/sec)")
    plt.title("Traffic shape changes throughput")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "uniform_vs_skewed.png", dpi=180)
    plt.close()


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
    fig, axis = plt.subplots(figsize=(8, 5))
    image = axis.imshow(data, aspect="auto", cmap="viridis")
    axis.set_xticks(range(len(max_loras_values)), labels=max_loras_values)
    axis.set_yticks(range(len(adapter_counts)), labels=adapter_counts)
    axis.set_xlabel("max_loras")
    axis.set_ylabel("Adapters loaded")
    axis.set_title(title)
    fig.colorbar(image, ax=axis)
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

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot([point[0] for point in points], [point[1] for point in points], marker="o", label="GPU memory")
    axis.plot([point[0] for point in points], [point[2] for point in points], marker="o", label="process memory")
    axis.set_xscale("log")
    axis.set_xlabel("Adapters loaded")
    axis.set_ylabel("Memory added after adapter load (GB)")
    axis.set_title("Adapter inventory is mostly host memory")
    axis.legend()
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
