"""FrontierMicro decoder-only Transformer: RMSNorm, real-valued RoPE, GQA, SwiGLU, KV-cache."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fm_lab.config import ModelConfig, kv_cache_bytes


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization without mean centering."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Real-valued RoPE precomputed in float32 (avoids complex ops for Apple MPS parity)."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        cos = self.cos_cached[offset : offset + seq_len].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[offset : offset + seq_len].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        q_rot = (q * cos) + (_rotate_half(q) * sin)
        k_rot = (k * cos) + (_rotate_half(k) * sin)
        return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with incremental KV-cache decoding."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.kv_groups
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = kv_cache[0].shape[2] if kv_cache is not None else 0
        q, k = rope(q, k, offset=past_len)

        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)
        next_cache = (k, v)

        k_exp = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_exp = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        drop_p = self.dropout if self.training else 0.0
        if past_len == 0:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, dropout_p=drop_p, is_causal=True)
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, dropout_p=drop_p, is_causal=False)
        else:
            total_len = k_exp.shape[2]
            mask = torch.zeros((seq_len, total_len), device=q.device, dtype=q.dtype)
            future_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=q.device, dtype=q.dtype),
                diagonal=1,
            )
            mask[:, past_len:] = future_mask
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, dropout_p=drop_p)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out), next_cache


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward block: W2(SiLU(W1(x)) * W3(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w3 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block combining GQA and SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.norm_2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFFN(config)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, next_cache = self.attn(self.norm_1(x), rope=rope, kv_cache=kv_cache)
        x = x + self.drop(attn_out)
        x = x + self.ffn(self.norm_2(x))
        return x, next_cache


class FrontierMicroDecoder(nn.Module):
    """From-scratch decoder language model with tied embeddings, RoPE, GQA, RMSNorm, SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, theta=config.rope_theta)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            pid = p.data_ptr()
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    def parameter_breakdown(self) -> dict[str, int]:
        emb = self.tok_emb.weight.numel()
        attn = 0
        ffn = 0
        norms = self.norm_f.weight.numel()
        for layer in self.layers:
            norms += layer.norm_1.weight.numel() + layer.norm_2.weight.numel()
            for lin in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj, layer.attn.o_proj):
                attn += lin.weight.numel() if hasattr(lin, "weight") else lin.weight_int8.numel()
            for lin in (layer.ffn.w1, layer.ffn.w2, layer.ffn.w3):
                ffn += lin.weight.numel() if hasattr(lin, "weight") else lin.weight_int8.numel()
        return {
            "embeddings": int(emb),
            "attention": int(attn),
            "swigluFfn": int(ffn),
            "rmsNorm": int(norms),
            "total": int(emb + attn + ffn + norms),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        bsz, seq_len = input_ids.shape
        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        if past_len + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds max_seq_len={self.config.max_seq_len}"
            )
        x = self.emb_drop(self.tok_emb(input_ids))
        next_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_cache = past_key_values[idx] if past_key_values is not None else None
            x, updated = layer(x, rope=self.rope, kv_cache=layer_cache)
            if use_cache:
                next_caches.append(updated)
        logits = self.lm_head(self.norm_f(x))
        return logits, (next_caches if use_cache else None)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
        tokenizer: Any | None = None,
        return_trace: bool = False,
        trace_steps: int = 16,
    ) -> dict[str, Any]:
        """Autoregressive generation using incremental KV-cache."""
        self.eval()
        device = next(self.parameters()).device
        prompt_ids = input_ids.to(device)
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        max_ctx = self.config.max_seq_len
        if prompt_ids.shape[1] >= max_ctx:
            prompt_ids = prompt_ids[:, -(max_ctx - 1) :]

        t0 = time.perf_counter()
        logits, kv_caches = self.forward(prompt_ids, use_cache=True)
        generated: list[int] = []
        trace: list[dict[str, Any]] = []
        next_logits = logits[:, -1, :]

        available = max(1, min(max_new_tokens, max_ctx - prompt_ids.shape[1]))
        for step in range(available):
            probs = torch.softmax(next_logits.float(), dim=-1)
            if temperature <= 0.0:
                next_id = int(torch.argmax(probs, dim=-1).item())
            else:
                scaled = torch.softmax((next_logits.float() / max(temperature, 1e-5)), dim=-1)
                sorted_probs, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                cum = torch.cumsum(sorted_probs, dim=-1)
                mask = (cum - sorted_probs) > top_p
                sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
                next_id = int(sorted_idx.gather(-1, sampled_pos).item())

            if return_trace and step < trace_steps:
                top_vals, top_ids = torch.topk(probs[0], k=5)
                candidates = []
                for pval, tid in zip(top_vals.tolist(), top_ids.tolist()):
                    piece = tokenizer.id_to_piece(tid) if tokenizer is not None else str(tid)
                    candidates.append({"id": int(tid), "piece": piece, "prob": round(float(pval), 4)})
                chosen_piece = tokenizer.id_to_piece(next_id) if tokenizer is not None else str(next_id)
                trace.append(
                    {
                        "step": step,
                        "chosenId": next_id,
                        "chosenPiece": chosen_piece,
                        "chosenProb": round(float(probs[0, next_id].item()), 4),
                        "topCandidates": candidates,
                    }
                )

            generated.append(next_id)
            if eos_token_id is not None and next_id == eos_token_id:
                break
            if prompt_ids.shape[1] + len(generated) >= max_ctx:
                break
            step_input = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, kv_caches = self.forward(step_input, past_key_values=kv_caches, use_cache=True)
            next_logits = logits[:, -1, :]

        if device.type == "mps":
            torch.mps.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_seq = prompt_ids.shape[1] + len(generated)
        return {
            "generated_ids": generated,
            "prompt_tokens": int(prompt_ids.shape[1]),
            "generated_tokens": len(generated),
            "latency_ms": round(elapsed_ms, 2),
            "tokens_per_sec": round((len(generated) / max(elapsed_ms / 1000.0, 1e-5)), 1),
            "kv_cache_bytes_fp16": kv_cache_bytes(self.config, seq_len=total_seq, batch_size=1, dtype_bytes=2),
            "trace": trace,
        }


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(model: FrontierMicroDecoder, path: str | Path) -> tuple[Path, str]:
    """Save weights as safetensors after stripping the tied `lm_head.weight` alias."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = {
        key: tensor.detach().to("cpu").contiguous()
        for key, tensor in model.state_dict().items()
        if not (model.config.tie_embeddings and key == "lm_head.weight")
    }
    save_file(state, str(target))
    return target, file_sha256(target)


def load_checkpoint(
    config: ModelConfig,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> FrontierMicroDecoder:
    """Load safetensors checkpoint and re-bind tied `lm_head.weight`."""
    model = FrontierMicroDecoder(config)
    state = load_file(str(path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected_missing = ["lm_head.weight"] if config.tie_embeddings else []
    if missing != expected_missing or unexpected:
        raise ValueError(f"Checkpoint mismatch at {path}: missing={missing}, unexpected={unexpected}")
    if config.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    model.to(device)
    model.eval()
    return model
