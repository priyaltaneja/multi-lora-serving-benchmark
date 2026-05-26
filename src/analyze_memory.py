from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _json_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        path
        for path in input_path.rglob("*.json")
        if "manifest" not in path.stem and not path.stem.startswith("status_")
    )


def _gb(snapshot: dict[str, Any] | None) -> float | None:
    if not snapshot or snapshot.get("allocated_mb") is None:
        return None
    return float(snapshot["allocated_mb"]) / 1024


def _rss_gb(snapshot: dict[str, Any] | None) -> float | None:
    if not snapshot or snapshot.get("process_rss_mb") is None:
        return None
    return float(snapshot["process_rss_mb"]) / 1024


def _delta_gb(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return after - before


def _per_adapter_mb(delta_gb: float | None, loaded_adapter_count: int) -> float | None:
    if delta_gb is None or not loaded_adapter_count:
        return None
    return delta_gb * 1024 / loaded_adapter_count


def _snapshots_by_label(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    snapshots = result.get("memory_snapshots") or []
    return {
        str(snapshot.get("label")): snapshot
        for snapshot in snapshots
        if isinstance(snapshot, dict) and snapshot.get("label")
    }


def _final_load_snapshot(result: dict[str, Any]) -> dict[str, Any] | None:
    snapshots = [
        snapshot
        for snapshot in (result.get("memory_snapshots") or [])
        if isinstance(snapshot, dict) and str(snapshot.get("label", "")).startswith("after_load_")
    ]
    if not snapshots:
        return None
    return max(snapshots, key=lambda item: int(item.get("loaded_adapter_count") or 0))


def _peak_gpu_gb(result: dict[str, Any]) -> float | None:
    values: list[float] = []
    for sample in result.get("gpu_samples") or []:
        if isinstance(sample, dict) and sample.get("allocated_mb") is not None:
            values.append(float(sample["allocated_mb"]) / 1024)
    for snapshot in result.get("memory_snapshots") or []:
        value = _gb(snapshot)
        if value is not None:
            values.append(value)
    return max(values) if values else None


def summarize_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    snapshots = _snapshots_by_label(result)
    host = snapshots.get("host_baseline")
    after_health = snapshots.get("after_health_before_load")
    after_probe = snapshots.get("after_probe")
    after_stop = snapshots.get("after_server_stop")
    after_load = _final_load_snapshot(result)
    probe = (result.get("probe_benchmark") or {}).get("aggregates") or {}
    server_config = result.get("server_config") or {}
    loaded_adapter_count = int(after_load.get("loaded_adapter_count") or 0) if after_load else 0

    host_gb = _gb(host)
    after_health_gb = _gb(after_health)
    after_load_gb = _gb(after_load)
    peak_probe_gb = _peak_gpu_gb(result)
    load_delta_gb = _delta_gb(after_load_gb, after_health_gb)
    rss_after_health_gb = _rss_gb(after_health)
    rss_after_load_gb = _rss_gb(after_load)
    rss_load_delta_gb = _delta_gb(rss_after_load_gb, rss_after_health_gb)

    return {
        "file": str(path),
        "ok": result.get("ok"),
        "model": result.get("model") or server_config.get("model"),
        "phase": result.get("phase"),
        "max_loras": result.get("max_loras") or server_config.get("max_loras"),
        "max_cpu_loras": server_config.get("max_cpu_loras"),
        "adapter_count": result.get("adapter_count"),
        "loaded_adapter_count": loaded_adapter_count,
        "concurrency": result.get("concurrency"),
        "distribution": result.get("distribution"),
        "host_baseline_gb": host_gb,
        "after_health_gb": after_health_gb,
        "after_load_gb": after_load_gb,
        "peak_probe_gb": peak_probe_gb,
        "after_stop_gb": _gb(after_stop),
        "server_idle_delta_gb": _delta_gb(after_health_gb, host_gb),
        "load_delta_gb": load_delta_gb,
        "probe_delta_gb": _delta_gb(peak_probe_gb, after_load_gb),
        "per_loaded_adapter_mb": _per_adapter_mb(load_delta_gb, loaded_adapter_count),
        "process_rss_after_health_gb": rss_after_health_gb,
        "process_rss_after_load_gb": rss_after_load_gb,
        "process_rss_after_probe_gb": _rss_gb(after_probe),
        "process_rss_load_delta_gb": rss_load_delta_gb,
        "process_rss_per_loaded_adapter_mb": _per_adapter_mb(
            rss_load_delta_gb, loaded_adapter_count
        ),
        "probe_success_rate": probe.get("success_rate"),
        "probe_throughput_tps": probe.get("throughput_tps"),
        "probe_ttft_p50_ms": probe.get("ttft_p50_ms"),
        "probe_ttft_p99_ms": probe.get("ttft_p99_ms"),
        "probe_total_p50_ms": probe.get("total_p50_ms"),
        "probe_total_p99_ms": probe.get("total_p99_ms"),
        "adapter_load_success_rate": (
            sum(1 for item in result.get("adapter_load_results") or [] if item.get("success"))
            / len(result.get("adapter_load_results") or [])
            if result.get("adapter_load_results")
            else None
        ),
        "vllm_memory_line_count": len((result.get("parsed_vllm_memory") or {}).get("memory_lines") or []),
        "error": result.get("error"),
    }


def analyze(input_path: Path, output_path: Path) -> None:
    rows = [summarize_result(path) for path in _json_files(input_path)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "ok",
        "model",
        "phase",
        "max_loras",
        "max_cpu_loras",
        "adapter_count",
        "loaded_adapter_count",
        "concurrency",
        "distribution",
        "host_baseline_gb",
        "after_health_gb",
        "after_load_gb",
        "peak_probe_gb",
        "after_stop_gb",
        "server_idle_delta_gb",
        "load_delta_gb",
        "probe_delta_gb",
        "per_loaded_adapter_mb",
        "process_rss_after_health_gb",
        "process_rss_after_load_gb",
        "process_rss_after_probe_gb",
        "process_rss_load_delta_gb",
        "process_rss_per_loaded_adapter_mb",
        "probe_success_rate",
        "probe_throughput_tps",
        "probe_ttft_p50_ms",
        "probe_ttft_p99_ms",
        "probe_total_p50_ms",
        "probe_total_p99_ms",
        "adapter_load_success_rate",
        "vllm_memory_line_count",
        "error",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize memory decomposition JSON files.")
    parser.add_argument("--input", type=Path, default=Path("results/memory_decomposition"))
    parser.add_argument("--output", type=Path, default=Path("results/memory_decomposition_summary.csv"))
    args = parser.parse_args()
    analyze(args.input, args.output)


if __name__ == "__main__":
    main()
