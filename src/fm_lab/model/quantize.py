"""Symmetric per-output-channel INT8 weight quantization for deployment sizing."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fm_lab.config import ModelConfig
from fm_lab.model.transformer import FrontierMicroDecoder, file_sha256


class Int8Linear(nn.Module):
    """Linear layer storing symmetric per-channel INT8 weights and FP32 scales."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.ones(out_features, dtype=torch.float32))
        if has_bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(cls, linear: nn.Linear) -> tuple[Int8Linear, float, float]:
        mod = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        with torch.no_grad():
            w = linear.weight.detach().float()
            max_abs = w.abs().amax(dim=1).clamp(min=1e-8)
            scale = max_abs / 127.0
            q = torch.clamp(torch.round(w / scale.unsqueeze(1)), -127, 127).to(torch.int8)
            mod.weight_int8.copy_(q)
            mod.scale.copy_(scale)
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias.detach().float())
            recon = q.float() * scale.unsqueeze(1)
            diff = (w - recon).abs()
            sq_err = float((diff * diff).sum().item())
            max_err = float(diff.max().item())
        return mod, sq_err, max_err

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.scale.to(x.dtype).unsqueeze(1)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _prepare_int8_structure(model: FrontierMicroDecoder) -> None:
    """Replace all attention & MLP linear projections with empty `Int8Linear` modules."""
    for layer in model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(layer.attn, attr)
            setattr(layer.attn, attr, Int8Linear(lin.in_features, lin.out_features, has_bias=lin.bias is not None))
        for attr in ("w1", "w2", "w3"):
            lin = getattr(layer.ffn, attr)
            setattr(layer.ffn, attr, Int8Linear(lin.in_features, lin.out_features, has_bias=lin.bias is not None))


def quantize_model_int8(model: FrontierMicroDecoder) -> tuple[FrontierMicroDecoder, dict[str, Any]]:
    """Clone `model` (typically DPO) and quantize all transformer linear layers to INT8."""
    q_model = copy.deepcopy(model).to("cpu")
    q_model.eval()
    if q_model.config.tie_embeddings:
        q_model.lm_head.weight = q_model.tok_emb.weight

    total_sq_err = 0.0
    total_quant_weights = 0
    max_abs_err = 0.0
    linear_layers_quantized = 0

    for layer in q_model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.attn, attr)
            q_lin, sq_err, m_err = Int8Linear.from_float(orig)
            setattr(layer.attn, attr, q_lin)
            total_sq_err += sq_err
            total_quant_weights += orig.weight.numel()
            max_abs_err = max(max_abs_err, m_err)
            linear_layers_quantized += 1
        for attr in ("w1", "w2", "w3"):
            orig = getattr(layer.ffn, attr)
            q_lin, sq_err, m_err = Int8Linear.from_float(orig)
            setattr(layer.ffn, attr, q_lin)
            total_sq_err += sq_err
            total_quant_weights += orig.weight.numel()
            max_abs_err = max(max_abs_err, m_err)
            linear_layers_quantized += 1

    device = next(model.parameters()).device
    q_model.to(device)
    if q_model.config.tie_embeddings:
        q_model.lm_head.weight = q_model.tok_emb.weight

    report = quantization_report(q_model, rmse=math.sqrt(total_sq_err / max(1, total_quant_weights)), max_err=max_abs_err, layers=linear_layers_quantized)
    return q_model, report


def quantization_report(
    q_model: FrontierMicroDecoder,
    rmse: float = 0.0,
    max_err: float = 0.0,
    layers: int = 0,
) -> dict[str, Any]:
    """Compute exact FP32, FP16, and INT8 memory footprints for all weights + buffers."""
    fp32_linear_bytes = 0
    int8_linear_bytes = 0
    other_fp32_bytes = 0
    other_fp16_bytes = 0

    seen_ptrs: set[int] = set()
    for name, mod in q_model.named_modules():
        if isinstance(mod, Int8Linear):
            fp32_linear_bytes += mod.weight_int8.numel() * 4
            int8_linear_bytes += mod.weight_int8.numel() * 1 + mod.scale.numel() * 4
            seen_ptrs.add(mod.weight_int8.data_ptr())
            seen_ptrs.add(mod.scale.data_ptr())

    for name, param in q_model.named_parameters():
        if param.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(param.data_ptr())
        other_fp32_bytes += param.numel() * 4
        other_fp16_bytes += param.numel() * 2

    total_fp32 = fp32_linear_bytes + other_fp32_bytes
    total_fp16 = (fp32_linear_bytes // 2) + other_fp16_bytes
    total_int8_hybrid = int8_linear_bytes + other_fp16_bytes
    return {
        "linearLayersQuantized": layers,
        "linearFp32Bytes": fp32_linear_bytes,
        "linearInt8Bytes": int8_linear_bytes,
        "linearCompressionRatio": round(fp32_linear_bytes / max(1, int8_linear_bytes), 2),
        "totalModelFp32Bytes": total_fp32,
        "totalModelFp16Bytes": total_fp16,
        "totalModelInt8Bytes": total_int8_hybrid,
        "totalCompressionVsFp32": round(total_fp32 / max(1, total_int8_hybrid), 2),
        "weightRmse": round(rmse, 6),
        "weightMaxAbsError": round(max_err, 6),
    }


def save_quantized_checkpoint(q_model: FrontierMicroDecoder, path: str | Path) -> tuple[Path, str]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = {
        key: tensor.detach().to("cpu").contiguous()
        for key, tensor in q_model.state_dict().items()
        if not (q_model.config.tie_embeddings and key == "lm_head.weight")
    }
    save_file(state, str(target))
    return target, file_sha256(target)


def load_quantized_checkpoint(
    config: ModelConfig,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> FrontierMicroDecoder:
    model = FrontierMicroDecoder(config)
    _prepare_int8_structure(model)
    state = load_file(str(path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected_missing = ["lm_head.weight"] if config.tie_embeddings else []
    if missing != expected_missing or unexpected:
        raise ValueError(f"Quantized checkpoint mismatch at {path}: missing={missing}, unexpected={unexpected}")
    if config.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    model.to(device)
    model.eval()
    return model
