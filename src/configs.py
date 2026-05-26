from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LoraSpec:
    r: int = 16
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    lora_alpha: int = 32
    base_model: str = "meta-llama/Llama-3.1-8B"
    hidden_size: int = 4096
    attention_head_dim: int = 128
    num_key_value_heads: int = 8
    num_layers: int = 32

    @property
    def key_value_hidden_size(self) -> int:
        return self.attention_head_dim * self.num_key_value_heads


@dataclass(frozen=True)
class ServerConfig:
    model: str = "meta-llama/Llama-3.1-8B"
    max_loras: int = 32
    max_cpu_loras: int = 256
    max_lora_rank: int = 16
    gpu_memory_utilization: float = 0.9
    port: int = 8000

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkConfig:
    num_requests: int = 1000
    warmup_requests: int = 50
    max_output_tokens: int = 128
    prompt_text: str = (
        "Summarize the key findings: "
        + "The quick brown fox jumps over the lazy dog. " * 12
    )
    request_timeout_s: int = 90

    def to_dict(self) -> dict:
        return asdict(self)


PHASE2_ADAPTER_COUNTS = [1, 10, 50, 100, 250, 500, 1000]
PHASE2_CONCURRENCY = [1, 8, 32]


def adapter_ids(count: int) -> list[str]:
    return [f"adapter_{i:04d}" for i in range(count)]
