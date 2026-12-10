"""Configuration dataclasses and compute/memory accounting helpers for FrontierMicro."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters for the ~2.66M-parameter FrontierMicro decoder."""

    name: str = "FrontierMicro-2.6M"
    vocab_size: int = 1536
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 512
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.05
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        return self.d_model // self.n_heads

    @property
    def kv_groups(self) -> int:
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        return self.n_heads // self.n_kv_heads

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["head_dim"] = self.head_dim
        d["kv_groups"] = self.kv_groups
        return d


@dataclass(frozen=True)
class TrainConfig:
    """Seeded lifecycle training budget calibrated for local Apple M4 Pro execution."""

    seed: int = 42
    pretrain_steps: int = 750
    batch_size: int = 32
    seq_len: int = 192
    pretrain_lr: float = 1.8e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 50

    sft_steps: int = 400
    sft_batch_size: int = 16
    sft_lr: float = 5.0e-4
    sft_eval_every: int = 40

    dpo_steps: int = 140
    dpo_batch_size: int = 12
    dpo_lr: float = 6.0e-5
    dpo_beta: float = 0.25
    dpo_eval_every: int = 20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_training_flops(n_params: int, total_tokens: int) -> float:
    """Standard 6 * N * D dense decoder training FLOPs approximation."""
    return float(6 * n_params * total_tokens)


def kv_cache_bytes(
    config: ModelConfig,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = 2,
    n_kv_heads: int | None = None,
) -> int:
    """Compute exact K+V cache footprint in bytes: 2 * L * B * H_kv * S * D_h * b."""
    kv_heads = config.n_kv_heads if n_kv_heads is None else n_kv_heads
    return 2 * config.n_layers * batch_size * kv_heads * seq_len * config.head_dim * dtype_bytes


def kv_cache_scaling_table(config: ModelConfig, context_lengths: tuple[int, ...] = (256, 2048, 8192, 32768, 131072)) -> list[dict[str, Any]]:
    """Compare GQA (2 KV heads) against standard MHA (6 KV heads) in FP16 across context lengths."""
    rows: list[dict[str, Any]] = []
    for ctx in context_lengths:
        gqa_bytes = kv_cache_bytes(config, seq_len=ctx, batch_size=1, dtype_bytes=2, n_kv_heads=config.n_kv_heads)
        mha_bytes = kv_cache_bytes(config, seq_len=ctx, batch_size=1, dtype_bytes=2, n_kv_heads=config.n_heads)
        rows.append(
            {
                "contextLength": ctx,
                "gqaBytes": gqa_bytes,
                "mhaBytes": mha_bytes,
                "gqaKiB": round(gqa_bytes / 1024, 2),
                "mhaKiB": round(mha_bytes / 1024, 2),
                "gqaMiB": round(gqa_bytes / (1024 * 1024), 3),
                "mhaMiB": round(mha_bytes / (1024 * 1024), 3),
                "reductionFactor": round(mha_bytes / max(1, gqa_bytes), 2),
            }
        )
    return rows


def estimate_architecture_scaling(
    name: str,
    n_params: int,
    total_tokens: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    context_length: int = 131072,
    linear_int8_ratio: float = 3.93,
) -> dict[str, Any]:
    """Compute exact 6ND pretraining FLOPs, weight storage, and GQA vs MHA KV cache at frontier scale."""
    training_flops = estimate_training_flops(n_params, total_tokens)
    flops_log10 = round(math.log10(max(1.0, training_flops)), 2)
    tokens_per_param = round(total_tokens / max(1, n_params), 1)
    gqa_kv_bytes = 2 * n_layers * n_kv_heads * context_length * head_dim * 2
    mha_kv_bytes = 2 * n_layers * n_heads * context_length * head_dim * 2
    kv_reduction = round(mha_kv_bytes / max(1, gqa_kv_bytes), 2)
    fp16_weights_gib = round((n_params * 2) / (1024**3), 4)
    # 1.05x N approximates symmetric per-channel INT8 weights plus FP16 embeddings/norms.
    int8_weights_gib = round((n_params * 1.05) / (1024**3), 4)
    return {
        "name": name,
        "nParams": n_params,
        "totalTokens": total_tokens,
        "tokensPerParam": tokens_per_param,
        "nLayers": n_layers,
        "nHeads": n_heads,
        "nKvHeads": n_kv_heads,
        "headDim": head_dim,
        "contextLength": context_length,
        "trainingFlops": training_flops,
        "flopsLog10": flops_log10,
        "fp16WeightsGiB": fp16_weights_gib,
        "int8WeightsGiB": int8_weights_gib,
        "linearInt8Ratio": linear_int8_ratio,
        "gqaKvGiB": round(gqa_kv_bytes / (1024**3), 4),
        "mhaKvGiB": round(mha_kv_bytes / (1024**3), 4),
        "kvReductionFactor": kv_reduction,
        "crossesEuGuidance1e23": flops_log10 >= 23.0,
        "crossesEuSystemic1e25": flops_log10 > 25.0,
        "crossesUsStateFrontier1e26": flops_log10 > 26.0,
    }


def build_scaling_presets(
    measured_cfg: ModelConfig,
    measured_params: int = 2_656_704,
    measured_tokens: int = 4_608_000,
) -> list[dict[str, Any]]:
    """Build four concrete model-scale presets bridging the 2.66M lab run to >10^26 frontier regimes."""
    specs = [
        (
            "frontier-micro",
            "FrontierMicro-2.6M (Measured Lab)",
            measured_params,
            measured_tokens,
            measured_cfg.n_layers,
            measured_cfg.n_heads,
            measured_cfg.n_kv_heads,
            measured_cfg.head_dim,
            measured_cfg.max_seq_len,
            "Measured local Apple Silicon MPS run",
        ),
        (
            "open-7b",
            "7B Dense Open-Weight Class",
            7_000_000_000,
            1_500_000_000_000,
            32,
            32,
            8,
            128,
            131072,
            "Inference-optimal overtrained 7B class (~214 tok/param)",
        ),
        (
            "enterprise-70b",
            "70B Dense Enterprise Class",
            70_000_000_000,
            15_000_000_000_000,
            80,
            64,
            8,
            128,
            131072,
            "Crosses non-binding EU 10^23 guidance; below 10^25 Art. 51(2)",
        ),
        (
            "frontier-450b",
            "450B+ Frontier Systemic-Risk Class",
            450_000_000_000,
            45_000_000_000_000,
            126,
            128,
            16,
            128,
            131072,
            "1.22e26 FLOPs: crosses EU Art. 51(2) (>10^25) and CA SB 53 / NY RAISE (>10^26)",
        ),
    ]
    presets: list[dict[str, Any]] = []
    for pid, title, n_p, n_tok, layers, heads, kv_heads, hdim, ctx, note in specs:
        entry = estimate_architecture_scaling(
            name=title,
            n_params=n_p,
            total_tokens=n_tok,
            n_layers=layers,
            n_heads=heads,
            n_kv_heads=kv_heads,
            head_dim=hdim,
            context_length=ctx,
        )
        entry["id"] = pid
        entry["note"] = note
        presets.append(entry)
    return presets
