"""Tests for FrontierMicro architecture: causal invariance, RoPE, KV-cache parity, safetensors."""

from __future__ import annotations

import math

import torch

from fm_lab.config import ModelConfig, estimate_training_flops, kv_cache_bytes
from fm_lab.model.transformer import FrontierMicroDecoder, load_checkpoint, save_checkpoint


def test_causal_attention_invariance():
    cfg = ModelConfig(vocab_size=64, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=32, dropout=0.0)
    model = FrontierMicroDecoder(cfg)
    model.eval()

    x1 = torch.tensor([[1, 5, 9, 12, 18, 22]], dtype=torch.long)
    x2 = x1.clone()
    x2[0, 4:] = torch.tensor([31, 44])

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Positions 0..3 must be invariant to changes at positions 4..5
    diff = (logits1[:, :4, :] - logits2[:, :4, :]).abs().max().item()
    assert diff < 1e-5


def test_kv_cache_matches_full_forward():
    cfg = ModelConfig(vocab_size=64, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=32, dropout=0.0)
    model = FrontierMicroDecoder(cfg)
    model.eval()

    seq = torch.tensor([[2, 7, 13, 19, 25, 33, 41]], dtype=torch.long)
    with torch.no_grad():
        full_logits, _ = model(seq)

        # Prefill first 4 tokens, then step token-by-token through remaining 3 tokens
        logits_prefill, cache = model(seq[:, :4], use_cache=True)
        step_logits = [logits_prefill]
        for idx in range(4, seq.shape[1]):
            l_step, cache = model(seq[:, idx : idx + 1], past_key_values=cache, use_cache=True)
            step_logits.append(l_step)
        cached_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4


def test_parameter_count_flops_kv_and_safetensors(tmp_path):
    cfg = ModelConfig()
    model = FrontierMicroDecoder(cfg)
    model.eval()
    assert model.count_parameters() == 2_656_704
    assert math.isclose(estimate_training_flops(2_656_704, 1_000_000), 6 * 2_656_704 * 1_000_000)

    # GQA (2 KV heads) uses 1/3 the KV cache of MHA (6 KV heads)
    gqa = kv_cache_bytes(cfg, seq_len=1024, batch_size=1, dtype_bytes=2, n_kv_heads=cfg.n_kv_heads)
    mha = kv_cache_bytes(cfg, seq_len=1024, batch_size=1, dtype_bytes=2, n_kv_heads=cfg.n_heads)
    assert mha == 3 * gqa

    ckpt_path = tmp_path / "test_model.safetensors"
    _, sha = save_checkpoint(model, ckpt_path)
    assert len(sha) == 64

    reloaded = load_checkpoint(cfg, ckpt_path, device="cpu")
    assert reloaded.lm_head.weight.data_ptr() == reloaded.tok_emb.weight.data_ptr()

    x = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = reloaded(x)
    assert (l1 - l2).abs().max().item() < 1e-6
