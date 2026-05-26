from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np


def start_vllm_server(config: dict[str, Any], log_path: str = "/tmp/vllm_server.log") -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("HF_HOME", "/data/model_cache")
    env.setdefault("TRANSFORMERS_CACHE", "/data/model_cache")
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    env.setdefault("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "True")
    download_dir = env.get("HF_HOME", "/data/model_cache")
    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(config["model"]),
        "--enable-lora",
        "--max-loras",
        str(config["max_loras"]),
        "--max-cpu-loras",
        str(config["max_cpu_loras"]),
        "--max-lora-rank",
        str(config["max_lora_rank"]),
        "--gpu-memory-utilization",
        str(config["gpu_memory_utilization"]),
        "--port",
        str(config["port"]),
        "--dtype",
        "float16",
        "--download-dir",
        download_dir,
    ]
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8")
    log_file.write("\n\n=== starting vLLM ===\n")
    log_file.write(" ".join(cmd) + "\n")
    log_file.flush()
    return subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)


def tail_file(path: str, lines: int = 120) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return "".join(handle.readlines()[-lines:])
    except FileNotFoundError:
        return ""


def wait_for_health(port: int, timeout: int = 300) -> bool:
    deadline = time.time() + timeout
    url = f"http://localhost:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM health check did not pass within {timeout}s")


def stop_server(proc: subprocess.Popen, timeout: int = 15) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout)


async def load_adapters_via_api(
    port: int, adapter_ids: list[str], adapter_dir: str
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    async with aiohttp.ClientSession() as session:
        for adapter_id in adapter_ids:
            t0 = time.perf_counter()
            payload = {"lora_name": adapter_id, "lora_path": f"{adapter_dir}/{adapter_id}"}
            error = None
            status = None
            try:
                async with session.post(
                    f"http://localhost:{port}/v1/load_lora_adapter", json=payload
                ) as resp:
                    status = resp.status
                    if resp.status != 200:
                        error = await resp.text()
            except Exception as exc:  # noqa: BLE001
                error = repr(exc)
            results.append(
                {
                    "adapter_id": adapter_id,
                    "load_time_ms": (time.perf_counter() - t0) * 1000,
                    "success": status == 200,
                    "status": status,
                    "error": error,
                }
            )
    return results


def select_adapters(
    adapters: list[str], num_requests: int, distribution: str, seed: int = 42
) -> list[str]:
    rng = np.random.default_rng(seed)
    if not adapters:
        raise ValueError("adapter list cannot be empty")
    if distribution == "uniform":
        return rng.choice(adapters, size=num_requests).tolist()
    if distribution == "zipf":
        raw = rng.zipf(a=1.5, size=max(num_requests * 2, 1))
        mapped = (raw - 1) % len(adapters)
        return [adapters[int(i)] for i in mapped[:num_requests]]
    raise ValueError(f"unknown distribution: {distribution}")


def _count_stream_chunk(decoded: str) -> int:
    if not decoded.startswith("data: "):
        return 0
    body = decoded[len("data: ") :]
    if body == "[DONE]":
        return 0
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return 0
    choices = payload.get("choices") or []
    if not choices:
        return 0
    return 1 if choices[0].get("text") else 0


async def send_single_request(
    session: aiohttp.ClientSession,
    port: int,
    adapter_name: str,
    prompt: str,
    max_tokens: int,
    request_timeout_s: int,
) -> dict[str, Any]:
    payload = {
        "model": adapter_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
    }
    t_start = time.perf_counter()
    ttft = None
    tokens = 0
    status = None
    error = None
    try:
        timeout = aiohttp.ClientTimeout(total=request_timeout_s)
        async with session.post(
            f"http://localhost:{port}/v1/completions", json=payload, timeout=timeout
        ) as resp:
            status = resp.status
            if resp.status != 200:
                error = await resp.text()
            else:
                async for line in resp.content:
                    decoded = line.decode("utf-8", errors="replace").strip()
                    if not decoded or decoded == "data: [DONE]":
                        continue
                    if ttft is None:
                        ttft = (time.perf_counter() - t_start) * 1000
                    tokens += _count_stream_chunk(decoded)
    except Exception as exc:  # noqa: BLE001
        error = repr(exc)
    total_ms = (time.perf_counter() - t_start) * 1000
    return {
        "ttft_ms": ttft,
        "total_ms": total_ms,
        "tokens": tokens,
        "adapter": adapter_name,
        "status": status,
        "success": status == 200 and error is None,
        "error": error,
        "output_tps": tokens / (total_ms / 1000) if total_ms > 0 else 0,
    }


async def _run_request_batch(
    port: int,
    selected_adapters: list[str],
    concurrency: int,
    prompt: str,
    max_tokens: int,
    request_timeout_s: int,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 16))
    async with aiohttp.ClientSession(connector=connector) as session:

        async def bounded(adapter_name: str) -> dict[str, Any]:
            async with semaphore:
                return await send_single_request(
                    session, port, adapter_name, prompt, max_tokens, request_timeout_s
                )

        return await asyncio.gather(*(bounded(name) for name in selected_adapters))


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.array(values, dtype=float), percentile))


def aggregate_metrics(metrics: list[dict[str, Any]], wall_time_s: float) -> dict[str, Any]:
    successes = [item for item in metrics if item.get("success")]
    ttfts = [float(item["ttft_ms"]) for item in successes if item.get("ttft_ms") is not None]
    totals = [float(item["total_ms"]) for item in successes if item.get("total_ms") is not None]
    total_tokens = sum(int(item.get("tokens") or 0) for item in successes)
    p50_total = _percentile(totals, 50)
    p99_total = _percentile(totals, 99)
    p50_ttft = _percentile(ttfts, 50)
    p99_ttft = _percentile(ttfts, 99)
    return {
        "request_count": len(metrics),
        "success_count": len(successes),
        "error_count": len(metrics) - len(successes),
        "success_rate": len(successes) / len(metrics) if metrics else 0.0,
        "wall_time_s": wall_time_s,
        "total_tokens": total_tokens,
        "throughput_tps": total_tokens / wall_time_s if wall_time_s > 0 else 0.0,
        "ttft_p50_ms": p50_ttft,
        "ttft_p99_ms": p99_ttft,
        "total_p50_ms": p50_total,
        "total_p99_ms": p99_total,
        "p99_p50_ratio": (p99_total / p50_total) if p50_total and p99_total else None,
        "ttft_mean_ms": statistics.fmean(ttfts) if ttfts else None,
        "total_mean_ms": statistics.fmean(totals) if totals else None,
    }


async def run_async_benchmark(
    port: int,
    adapter_ids: list[str],
    num_requests: int,
    concurrency: int,
    prompt: str,
    max_tokens: int,
    distribution: str,
    warmup: int,
    request_timeout_s: int = 90,
) -> dict[str, Any]:
    if warmup:
        warmup_adapters = select_adapters(adapter_ids, warmup, distribution, seed=7)
        await _run_request_batch(
            port, warmup_adapters, concurrency, prompt, max_tokens, request_timeout_s
        )
    selected = select_adapters(adapter_ids, num_requests, distribution, seed=42)
    t0 = time.perf_counter()
    metrics = await _run_request_batch(
        port, selected, concurrency, prompt, max_tokens, request_timeout_s
    )
    wall_time_s = time.perf_counter() - t0
    return {
        "per_request_metrics": metrics,
        "aggregates": aggregate_metrics(metrics, wall_time_s),
    }


class GpuMonitor:
    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self.error: str | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self._stop.is_set():
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                self.samples.append(
                    {
                        "timestamp": time.time(),
                        "allocated_mb": mem.used / (1024**2),
                        "total_mb": mem.total / (1024**2),
                        "utilization_pct": util.gpu,
                    }
                )
                time.sleep(self.interval_s)
        except Exception as exc:  # noqa: BLE001
            self.error = repr(exc)

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self.error:
            self.samples.append({"timestamp": time.time(), "error": self.error})
        return self.samples


def snapshot_gpu_memory() -> dict[str, Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return {
            "allocated_mb": mem.used / (1024**2),
            "total_mb": mem.total / (1024**2),
            "utilization_pct": util.gpu,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}
