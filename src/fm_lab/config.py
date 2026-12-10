"""Configuration dataclasses and compute/memory accounting helpers for FrontierMicro."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
