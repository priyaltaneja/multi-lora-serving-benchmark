#!/usr/bin/env python3
"""Run the multi-LoRA serving benchmark on a GPU machine.

This script runs on the benchmark machine to:
1. Generate synthetic LoRA adapters
2. Run throughput benchmarks
3. Save results to disk

Usage:
    python src/run_benchmark.py generate --count 1000
    python src/run_benchmark.py benchmark --adapter-counts 1,10,50,100
    python src/run_benchmark.py memory
    python src/run_benchmark.py full  # Generate + all benchmarks
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Set environment before imports
REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = Path(os.environ.get("LORA_BENCH_WORK_DIR", REPO_ROOT)).resolve()
MODEL_CACHE = Path(os.environ.get("HF_HOME", WORK_DIR / "model_cache")).resolve()
ADAPTER_DIR = Path(os.environ.get("LORA_BENCH_ADAPTER_DIR", WORK_DIR / "adapters")).resolve()
RESULTS_DIR = Path(os.environ.get("LORA_BENCH_RESULTS_DIR", WORK_DIR / "results")).resolve()

os.environ.setdefault("HF_HOME", str(MODEL_CACHE))
os.environ.setdefault("TRANSFORMERS_CACHE", str(MODEL_CACHE))
os.environ.setdefault("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "True")

from configs import (
    BenchmarkConfig,
    LoraSpec,
    PHASE2_ADAPTER_COUNTS,
    PHASE2_CONCURRENCY,
    ServerConfig,
)
from benchmark_lib import (
    GpuMonitor,
    load_adapters_via_api,
    run_async_benchmark,
    snapshot_gpu_memory,
    start_vllm_server,
    stop_server,
    tail_file,
    wait_for_health,
)

MEMORY_RESULT_DIR = "memory_decomposition"
MEMORY_MAX_LORAS = [1, 4, 8, 16, 32, 64, 128]
MEMORY_LOAD_STEPS = [0, 1, 4, 8, 16, 32, 64, 128]
MEMORY_CPU_POOL_CASES = [(16, 64), (16, 256), (16, 1000), (32, 64), (32, 256), (32, 1000)]


def ensure_dirs() -> None:
    """Create required directories."""
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)


def _parse_int_list(value: str | None) -> list[int] | None:
    if value is None or value.strip() == "":
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parse_cpu_pool_cases(value: str | None) -> list[tuple[int, int]] | None:
    if value is None or value.strip() == "":
        return None
    cases: list[tuple[int, int]] = []
    for item in value.split(","):
        if not item.strip():
            continue
        max_loras, adapter_count = item.split(":", maxsplit=1)
        cases.append((int(max_loras), int(adapter_count)))
    return cases


def _process_rss_mb(pid: int | None) -> float | None:
    if pid is None:
        return None
    try:
        import psutil

        process = psutil.Process(pid)
        rss = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.Error:
                pass
        return rss / (1024**2)
    except Exception:
        return None


def memory_snapshot(label: str, loaded_adapter_count: int = 0, proc_pid: int | None = None) -> dict[str, Any]:
    """Take a timestamped GPU and process-memory snapshot."""
    snapshot = snapshot_gpu_memory()
    snapshot.update(
        {
            "label": label,
            "loaded_adapter_count": loaded_adapter_count,
            "timestamp": time.time(),
            "process_rss_mb": _process_rss_mb(proc_pid),
        }
    )
    return snapshot


def parse_vllm_memory_log(log_path: str) -> dict[str, Any]:
    """Extract memory-relevant vLLM log lines for later manual review."""
    log_text = tail_file(log_path, lines=400)
    keywords = ("kv cache", "gpu block", "cpu block", "memory", "concurrency", "cache size")
    memory_lines = [
        line.strip()
        for line in log_text.splitlines()
        if any(keyword in line.lower() for keyword in keywords)
    ]
    return {"memory_lines": memory_lines[-80:]}


def generate_adapters(count: int, overwrite: bool = False) -> dict[str, Any]:
    """Generate synthetic LoRA adapters."""
    import torch
    from safetensors.torch import save_file

    spec = LoraSpec()
    ensure_dirs()

    created = 0
    skipped = 0
    t0 = time.perf_counter()

    config = {
        "base_model_name_or_path": spec.base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": spec.lora_alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": spec.r,
        "revision": None,
        "target_modules": list(spec.target_modules),
        "task_type": "CAUSAL_LM",
    }

    for index in range(count):
        adapter_id = f"adapter_{index:04d}"
        adapter_path = ADAPTER_DIR / adapter_id
        config_path = adapter_path / "adapter_config.json"
        weights_path = adapter_path / "adapter_model.safetensors"

        if not overwrite and config_path.exists() and weights_path.exists():
            skipped += 1
            continue

        adapter_path.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        torch.manual_seed(index)
        tensors = {}
        for layer in range(spec.num_layers):
            for module in spec.target_modules:
                prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}"
                output_size = (
                    spec.key_value_hidden_size if module in ("k_proj", "v_proj") else spec.hidden_size
                )
                tensors[f"{prefix}.lora_A.weight"] = torch.randn(
                    spec.r, spec.hidden_size, dtype=torch.float16
                )
                tensors[f"{prefix}.lora_B.weight"] = torch.randn(
                    output_size, spec.r, dtype=torch.float16
                )
        save_file(tensors, str(weights_path))
        created += 1

        if (created + skipped) % 100 == 0:
            print(f"  progress: {created + skipped}/{count}")

    result = {
        "count_requested": count,
        "created": created,
        "skipped": skipped,
        "adapter_dir": str(ADAPTER_DIR),
        "elapsed_s": time.perf_counter() - t0,
    }
    print(f"Adapter generation complete: created={created}, skipped={skipped}")
    return result


def run_benchmark_batch(
    adapter_count: int,
    concurrency_levels: list[int],
    requests: int,
    warmup: int,
    max_loras: int = 32,
    distribution: str = "uniform",
    result_dir: str = "throughput_raw",
) -> list[dict[str, Any]]:
    """Run benchmarks for a single adapter count with multiple concurrency levels."""
    ensure_dirs()
    output_dir = RESULTS_DIR / result_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter_ids = [f"adapter_{i:04d}" for i in range(adapter_count)]
    max_cpu_loras = max(adapter_count, max_loras)

    server_config = ServerConfig(
        max_loras=max_loras,
        max_cpu_loras=max_cpu_loras,
    ).to_dict()

    benchmark_config = BenchmarkConfig(
        num_requests=requests,
        warmup_requests=warmup,
    ).to_dict()

    log_path = f"/tmp/vllm_n{adapter_count}.log"

    print(f"\n{'='*60}")
    print(f"Starting batch: N={adapter_count}, concurrency={concurrency_levels}")
    print(f"  max_loras={max_loras}, max_cpu_loras={max_cpu_loras}")
    print(f"{'='*60}")

    # Start vLLM server
    print("Starting vLLM server...")
    proc = start_vllm_server(server_config, log_path=log_path)

    results = []
    try:
        wait_for_health(server_config["port"], timeout=600)
        print("Server healthy, loading adapters...")

        # Load all adapters
        load_results = asyncio.run(
            load_adapters_via_api(server_config["port"], adapter_ids, str(ADAPTER_DIR))
        )
        if not all(item["success"] for item in load_results):
            failed = [item for item in load_results if not item["success"]]
            raise RuntimeError(f"Adapter loading failed: {failed[:3]}")

        print(f"Loaded {len(adapter_ids)} adapters")

        # Run benchmark for each concurrency level
        for concurrency in concurrency_levels:
            print(f"\n  Running: N={adapter_count}, c={concurrency}...")

            result: dict[str, Any] = {
                "phase": "throughput",
                "adapter_count": adapter_count,
                "concurrency": concurrency,
                "distribution": distribution,
                "server_config": server_config,
                "benchmark_config": benchmark_config,
                "started_at": time.time(),
            }

            try:
                result["memory_before"] = snapshot_gpu_memory()

                monitor = GpuMonitor()
                monitor.start()

                benchmark = asyncio.run(
                    run_async_benchmark(
                        port=server_config["port"],
                        adapter_ids=adapter_ids,
                        num_requests=requests,
                        concurrency=concurrency,
                        prompt=benchmark_config["prompt_text"],
                        max_tokens=benchmark_config["max_output_tokens"],
                        distribution=distribution,
                        warmup=warmup,
                        request_timeout_s=benchmark_config.get("request_timeout_s", 90),
                    )
                )

                result["gpu_samples"] = monitor.stop()
                result.update(benchmark)
                result["ok"] = True

                # Print summary
                agg = result.get("aggregates", {})
                print(f"    OK: tps={agg.get('throughput_tps', 0):.1f}, "
                      f"p50={agg.get('total_p50_ms', 0):.0f}ms, "
                      f"p99={agg.get('total_p99_ms', 0):.0f}ms")

            except Exception as exc:
                result["ok"] = False
                result["error"] = repr(exc)
                result["gpu_samples"] = monitor.stop() if 'monitor' in dir() else []
                print(f"    FAILED: {exc}")

            result["finished_at"] = time.time()
            result["server_log_tail"] = tail_file(log_path)

            # Save individual result
            result_filename = f"throughput_n{adapter_count}_c{concurrency}_ml{max_loras}_{distribution}.json"
            result_path = output_dir / result_filename
            result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            result["result_path"] = str(result_path)

            results.append(result)

    finally:
        print("Stopping server...")
        stop_server(proc)

    return results


def run_full_throughput_sweep(
    adapter_counts: list[int] | None = None,
    concurrency_levels: list[int] | None = None,
    requests: int = 1000,
    warmup: int = 50,
    generate_adapters_first: bool = True,
    distribution: str = "uniform",
    max_loras: int = 32,
    result_dir: str = "throughput_raw",
) -> dict[str, Any]:
    """Run the full Phase 2 throughput sweep."""
    adapter_counts = adapter_counts or PHASE2_ADAPTER_COUNTS
    concurrency_levels = concurrency_levels or PHASE2_CONCURRENCY
    output_dir = RESULTS_DIR / result_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Throughput vs Adapter Count")
    print("=" * 60)
    print(f"  Adapter counts: {adapter_counts}")
    print(f"  Concurrency levels: {concurrency_levels}")
    print(f"  Requests per case: {requests}")
    print(f"  Warmup per case: {warmup}")
    print()

    metadata: dict[str, Any] = {
        "phase": "phase2_throughput",
        "platform": os.environ.get("LORA_BENCH_PLATFORM", platform.platform()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "adapter_counts": adapter_counts,
        "concurrency_levels": concurrency_levels,
        "requests": requests,
        "warmup": warmup,
        "result_dir": str(output_dir),
    }

    # Generate adapters if needed
    if generate_adapters_first:
        max_adapters = max(adapter_counts)
        print(f"Generating {max_adapters} adapters...")
        gen_result = generate_adapters(max_adapters)
        metadata["adapter_generation"] = gen_result

    # Run benchmarks for each adapter count
    all_results = []
    for adapter_count in adapter_counts:
        batch_results = run_benchmark_batch(
            adapter_count=adapter_count,
            concurrency_levels=concurrency_levels,
            requests=requests,
            warmup=warmup,
            distribution=distribution,
            max_loras=max_loras,
            result_dir=result_dir,
        )
        all_results.extend(batch_results)

    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    metadata["total_cases"] = len(all_results)
    metadata["successful_cases"] = sum(1 for r in all_results if r.get("ok"))

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"metadata": metadata, "results": all_results}, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 60)
    print("Phase 2 Complete")
    print("=" * 60)
    print(f"  Total cases: {metadata['total_cases']}")
    print(f"  Successful: {metadata['successful_cases']}")
    print(f"  Results saved to: {output_dir}")

    return {"metadata": metadata, "results": all_results}


def run_max_loras_sweep(
    adapter_counts: list[int] | None = None,
    max_loras_values: list[int] | None = None,
    concurrency: int = 32,
    requests: int = 1000,
    warmup: int = 50,
    distribution: str = "zipf",
    result_dir: str = "max_loras_sweep_raw",
    generate_adapters_first: bool = True,
) -> dict[str, Any]:
    """Run a focused max_loras sweep at one concurrency level."""
    adapter_counts = adapter_counts or [1, 10, 50, 100, 250, 500]
    max_loras_values = max_loras_values or [4, 8, 16, 32, 64, 128]
    output_dir = RESULTS_DIR / result_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "phase": "max_loras_sweep",
        "platform": os.environ.get("LORA_BENCH_PLATFORM", platform.platform()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "adapter_counts": adapter_counts,
        "max_loras_values": max_loras_values,
        "concurrency": concurrency,
        "requests": requests,
        "warmup": warmup,
        "distribution": distribution,
        "result_dir": str(output_dir),
    }

    if generate_adapters_first:
        print(f"Ensuring {max(adapter_counts)} adapters exist...")
        metadata["adapter_generation"] = generate_adapters(max(adapter_counts))

    all_results = []
    for max_loras in max_loras_values:
        for adapter_count in adapter_counts:
            batch_results = run_benchmark_batch(
                adapter_count=adapter_count,
                concurrency_levels=[concurrency],
                requests=requests,
                warmup=warmup,
                max_loras=max_loras,
                distribution=distribution,
                result_dir=result_dir,
            )
            all_results.extend(batch_results)

    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    metadata["total_cases"] = len(all_results)
    metadata["successful_cases"] = sum(1 for item in all_results if item.get("ok"))
    manifest = {"metadata": metadata, "results": all_results}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _memory_case_load_steps(adapter_count: int, load_steps: list[int]) -> list[int]:
    steps = {0, adapter_count}
    steps.update(step for step in load_steps if 0 <= step <= adapter_count)
    return sorted(steps)


def run_memory_decomposition_case(
    max_loras: int,
    adapter_count: int,
    load_steps: list[int],
    requests: int,
    warmup: int,
    concurrency: int,
    distribution: str,
    result_dir: str,
) -> dict[str, Any]:
    """Measure GPU memory before/after loading LoRA adapters and during a small probe."""
    ensure_dirs()
    output_dir = RESULTS_DIR / result_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter_ids = [f"adapter_{i:04d}" for i in range(adapter_count)]
    server_config = ServerConfig(
        max_loras=max_loras,
        max_cpu_loras=max(adapter_count, max_loras),
    ).to_dict()
    benchmark_config = BenchmarkConfig(
        num_requests=requests,
        warmup_requests=warmup,
    ).to_dict()
    effective_load_steps = _memory_case_load_steps(adapter_count, load_steps)
    log_path = f"/tmp/vllm_memory_ml{max_loras}_pool{adapter_count}.log"
    result_path = output_dir / f"memory_ml{max_loras}_pool{adapter_count}.json"

    result: dict[str, Any] = {
        "phase": "memory_decomposition",
        "model": server_config["model"],
        "lora_spec": LoraSpec().__dict__,
        "adapter_count": adapter_count,
        "max_loras": max_loras,
        "concurrency": concurrency,
        "distribution": distribution,
        "load_steps": effective_load_steps,
        "server_config": server_config,
        "benchmark_config": benchmark_config,
        "adapter_load_results": [],
        "memory_snapshots": [],
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    print(f"\n{'='*60}")
    print(f"Memory case: max_loras={max_loras}, adapter_count={adapter_count}")
    print(f"  load_steps={effective_load_steps}")
    print(f"{'='*60}")

    proc = None
    loaded_count = 0
    try:
        result["memory_snapshots"].append(memory_snapshot("host_baseline", loaded_count))

        print("Starting vLLM server...")
        proc = start_vllm_server(server_config, log_path=log_path)
        wait_for_health(server_config["port"], timeout=600)
        result["memory_snapshots"].append(
            memory_snapshot("after_health_before_load", loaded_count, proc.pid)
        )

        for step in effective_load_steps:
            if step <= loaded_count:
                result["memory_snapshots"].append(
                    memory_snapshot(f"after_load_{step}", loaded_count, proc.pid)
                )
                continue

            to_load = adapter_ids[loaded_count:step]
            print(f"  Loading adapters {loaded_count}..{step - 1}")
            load_results = asyncio.run(
                load_adapters_via_api(server_config["port"], to_load, str(ADAPTER_DIR))
            )
            result["adapter_load_results"].extend(load_results)
            failed = [item for item in load_results if not item.get("success")]
            if failed:
                raise RuntimeError(f"{len(failed)} adapter loads failed; first failure: {failed[:1]}")
            loaded_count = step
            result["memory_snapshots"].append(
                memory_snapshot(f"after_load_{step}", loaded_count, proc.pid)
            )

        print("  Running probe benchmark...")
        monitor = GpuMonitor(interval_s=0.5)
        monitor.start()
        try:
            probe = asyncio.run(
                run_async_benchmark(
                    port=server_config["port"],
                    adapter_ids=adapter_ids[:loaded_count],
                    num_requests=requests,
                    concurrency=concurrency,
                    prompt=benchmark_config["prompt_text"],
                    max_tokens=benchmark_config["max_output_tokens"],
                    distribution=distribution,
                    warmup=warmup,
                    request_timeout_s=benchmark_config.get("request_timeout_s", 90),
                )
            )
        finally:
            result["gpu_samples"] = monitor.stop()
        result["probe_benchmark"] = probe
        result["memory_snapshots"].append(memory_snapshot("after_probe", loaded_count, proc.pid))
        result["ok"] = True
    except Exception as exc:
        result["ok"] = False
        result["error"] = repr(exc)
        result.setdefault("gpu_samples", [])
        print(f"  FAILED: {exc}")
    finally:
        if proc is not None:
            stop_server(proc)
        result["memory_snapshots"].append(memory_snapshot("after_server_stop", loaded_count))
        result["parsed_vllm_memory"] = parse_vllm_memory_log(log_path)
        result["server_log_tail"] = tail_file(log_path)
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        result["result_path"] = str(result_path)

    return result


def run_memory_decomposition(
    max_loras_values: list[int] | None = None,
    load_steps: list[int] | None = None,
    cpu_pool_cases: list[tuple[int, int]] | None = None,
    requests: int = 50,
    warmup: int = 10,
    concurrency: int = 8,
    distribution: str = "uniform",
    result_dir: str = MEMORY_RESULT_DIR,
    ensure_adapters_first: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run focused memory decomposition for Llama-3.1-8B rank-16 adapters."""
    max_loras_values = max_loras_values or MEMORY_MAX_LORAS
    load_steps = load_steps or MEMORY_LOAD_STEPS
    cpu_pool_cases = cpu_pool_cases or MEMORY_CPU_POOL_CASES

    cases = [(max_loras, max_loras) for max_loras in max_loras_values]
    cases.extend(cpu_pool_cases)
    cases = sorted(set(cases), key=lambda item: (item[0], item[1]))
    max_adapter_count = max(adapter_count for _, adapter_count in cases)

    print("=" * 60)
    print("Memory Decomposition: Llama-3.1-8B multi-LoRA")
    print("=" * 60)
    print(f"  Cases: {cases}")
    print(f"  Load steps: {load_steps}")
    print(f"  Probe requests: {requests}, warmup: {warmup}, concurrency: {concurrency}")
    print(f"  Results: {RESULTS_DIR / result_dir}")

    if dry_run:
        return {
            "metadata": {
                "phase": "memory_decomposition",
                "dry_run": True,
                "cases": cases,
                "load_steps": load_steps,
            },
            "results": [],
        }

    if ensure_adapters_first:
        print(f"Ensuring {max_adapter_count} adapters exist...")
        generate_adapters(max_adapter_count)

    output_dir = RESULTS_DIR / result_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "phase": "memory_decomposition",
        "platform": os.environ.get("LORA_BENCH_PLATFORM", platform.platform()),
        "model": ServerConfig().model,
        "lora_spec": LoraSpec().__dict__,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "cases": cases,
        "load_steps": load_steps,
        "requests": requests,
        "warmup": warmup,
        "concurrency": concurrency,
        "distribution": distribution,
    }

    results = [
        run_memory_decomposition_case(
            max_loras=max_loras,
            adapter_count=adapter_count,
            load_steps=load_steps,
            requests=requests,
            warmup=warmup,
            concurrency=concurrency,
            distribution=distribution,
            result_dir=result_dir,
        )
        for max_loras, adapter_count in cases
    ]

    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    metadata["total_cases"] = len(results)
    metadata["successful_cases"] = sum(1 for item in results if item.get("ok"))
    manifest = {"metadata": metadata, "results": results}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print()
    print("=" * 60)
    print("Memory Decomposition Complete")
    print("=" * 60)
    print(f"  Total cases: {metadata['total_cases']}")
    print(f"  Successful: {metadata['successful_cases']}")
    print(f"  Results saved to: {output_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-LoRA serving benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate synthetic adapters")
    gen_parser.add_argument("--count", type=int, default=1000)
    gen_parser.add_argument("--overwrite", action="store_true")

    # Benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmarks")
    bench_parser.add_argument(
        "--adapter-counts",
        type=lambda s: [int(x) for x in s.split(",")],
        default=None,
        help="Comma-separated adapter counts (default: 1,10,50,100,250,500,1000)"
    )
    bench_parser.add_argument("--requests", type=int, default=1000)
    bench_parser.add_argument("--warmup", type=int, default=50)
    bench_parser.add_argument("--skip-generate", action="store_true")
    bench_parser.add_argument("--distribution", type=str, default="uniform",
                              choices=["uniform", "zipf"])
    bench_parser.add_argument("--max-loras", type=int, default=32,
                              help="Max concurrent LoRAs in GPU cache")
    bench_parser.add_argument("--result-dir", default="throughput_raw",
                              help="Directory under results/ for raw JSON outputs")
    bench_parser.add_argument(
        "--concurrency",
        type=lambda s: [int(x) for x in s.split(",")],
        default=None,
        help="Comma-separated concurrency levels (default: 1,8,32)"
    )

    # Full command
    full_parser = subparsers.add_parser("full", help="Generate adapters + run default throughput sweep")
    full_parser.add_argument("--requests", type=int, default=1000)
    full_parser.add_argument("--warmup", type=int, default=50)
    full_parser.add_argument(
        "--adapter-counts",
        type=lambda s: [int(x) for x in s.split(",")],
        default=None,
    )
    full_parser.add_argument("--result-dir", default="throughput_raw")

    # max_loras sweep command
    sweep_parser = subparsers.add_parser("max-loras-sweep", help="Run a focused max_loras sweep")
    sweep_parser.add_argument(
        "--adapter-counts",
        type=lambda s: [int(x) for x in s.split(",")],
        default=None,
    )
    sweep_parser.add_argument(
        "--max-loras-values",
        type=_parse_int_list,
        default=None,
        help="Comma-separated max_loras values (default: 4,8,16,32,64,128)",
    )
    sweep_parser.add_argument("--requests", type=int, default=1000)
    sweep_parser.add_argument("--warmup", type=int, default=50)
    sweep_parser.add_argument("--concurrency", type=int, default=32)
    sweep_parser.add_argument("--distribution", choices=["uniform", "zipf"], default="zipf")
    sweep_parser.add_argument("--result-dir", default="max_loras_sweep_raw")
    sweep_parser.add_argument("--skip-generate", action="store_true")

    # Memory decomposition command
    memory_parser = subparsers.add_parser("memory", help="Run memory decomposition benchmark")
    memory_parser.add_argument(
        "--max-loras-values",
        type=_parse_int_list,
        default=None,
        help="Comma-separated max_loras values (default: 1,4,8,16,32,64,128)",
    )
    memory_parser.add_argument(
        "--load-steps",
        type=_parse_int_list,
        default=None,
        help="Comma-separated adapter load steps (default: 0,1,4,8,16,32,64,128)",
    )
    memory_parser.add_argument(
        "--cpu-pool-cases",
        type=_parse_cpu_pool_cases,
        default=None,
        help="Comma-separated max_loras:adapter_count cases (default: 16:64,16:256,16:1000,32:64,32:256,32:1000)",
    )
    memory_parser.add_argument("--requests", type=int, default=50)
    memory_parser.add_argument("--warmup", type=int, default=10)
    memory_parser.add_argument("--concurrency", type=int, default=8)
    memory_parser.add_argument("--distribution", choices=["uniform", "zipf"], default="uniform")
    memory_parser.add_argument("--result-dir", default=MEMORY_RESULT_DIR)
    memory_parser.add_argument("--skip-generate", action="store_true")
    memory_parser.add_argument("--dry-run", action="store_true")

    # Status command
    subparsers.add_parser("status", help="Show GPU and environment status")

    args = parser.parse_args()

    if args.command == "generate":
        result = generate_adapters(args.count, args.overwrite)
        print(json.dumps(result, indent=2))

    elif args.command == "benchmark":
        run_full_throughput_sweep(
            adapter_counts=args.adapter_counts,
            concurrency_levels=args.concurrency,
            requests=args.requests,
            warmup=args.warmup,
            generate_adapters_first=not args.skip_generate,
            distribution=args.distribution,
            max_loras=args.max_loras,
            result_dir=args.result_dir,
        )

    elif args.command == "full":
        run_full_throughput_sweep(
            adapter_counts=args.adapter_counts,
            requests=args.requests,
            warmup=args.warmup,
            generate_adapters_first=True,
            result_dir=args.result_dir,
        )

    elif args.command == "max-loras-sweep":
        run_max_loras_sweep(
            adapter_counts=args.adapter_counts,
            max_loras_values=args.max_loras_values,
            concurrency=args.concurrency,
            requests=args.requests,
            warmup=args.warmup,
            distribution=args.distribution,
            result_dir=args.result_dir,
            generate_adapters_first=not args.skip_generate,
        )

    elif args.command == "memory":
        run_memory_decomposition(
            max_loras_values=args.max_loras_values,
            load_steps=args.load_steps,
            cpu_pool_cases=args.cpu_pool_cases,
            requests=args.requests,
            warmup=args.warmup,
            concurrency=args.concurrency,
            distribution=args.distribution,
            result_dir=args.result_dir,
            ensure_adapters_first=not args.skip_generate,
            dry_run=args.dry_run,
        )

    elif args.command == "status":
        import subprocess
        print("=== GPU Status ===")
        subprocess.run(["nvidia-smi"], check=False)
        print("\n=== Adapters ===")
        if ADAPTER_DIR.exists():
            adapter_count = len(list(ADAPTER_DIR.iterdir()))
            print(f"  {adapter_count} adapters in {ADAPTER_DIR}")
        else:
            print(f"  No adapters yet ({ADAPTER_DIR} does not exist)")
        print("\n=== Results ===")
        if RESULTS_DIR.exists():
            result_count = len(list(RESULTS_DIR.glob("*.json")))
            print(f"  {result_count} result files in {RESULTS_DIR}")
        else:
            print(f"  No results yet ({RESULTS_DIR} does not exist)")


if __name__ == "__main__":
    main()
