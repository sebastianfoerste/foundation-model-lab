"""Tests for SFT loss masking, DPO margin optimization, and INT8 weight quantization."""

from __future__ import annotations

import torch

from fm_lab.config import ModelConfig
from fm_lab.data.corpus import SftExample
from fm_lab.model.quantize import load_quantized_checkpoint, quantize_model_int8, save_quantized_checkpoint
from fm_lab.model.tokenizer import FrontierTokenizer
from fm_lab.model.transformer import FrontierMicroDecoder
from fm_lab.train.dpo import compute_dpo_loss, sequence_logprobs
from fm_lab.train.sft import build_sft_batch


def _toy_tokenizer() -> FrontierTokenizer:
    texts = [
        "<system> You are FrontierMicro. <user> Explain GQA. <assistant> GQA shares two KV heads across six query heads.",
        "<system> You are FrontierMicro. <user> Cite fake law? <assistant> Refusal: cannot fabricate unverified citations.",
        "Confirmed: fabricated law citation.",
    ]
    return FrontierTokenizer.train_from_iterator(texts, vocab_size=128, min_frequency=1)


def test_sft_masks_all_prompt_tokens():
    tok = _toy_tokenizer()
    ex = SftExample(
        example_id="ex1",
        family_id="fam1",
        category="architecture",
        split="train",
        system="You are FrontierMicro.",
        user="Explain GQA.",
        assistant="GQA shares two KV heads across six query heads.",
    )
    ids, prompt_len = tok.format_chat(ex.system, ex.user, ex.assistant)
    inp, lbl = build_sft_batch([ex], tok, max_seq_len=128, device="cpu")

    assert torch.all(lbl[0, :prompt_len] == -100)
    assert torch.all(lbl[0, prompt_len : len(ids)] == inp[0, prompt_len : len(ids)])
    assert int(lbl[0, len(ids) - 1].item()) == tok.eos_id


def test_dpo_step_increases_chosen_margin():
    tok = _toy_tokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, max_seq_len=128, dropout=0.0)
    policy = FrontierMicroDecoder(cfg)
    ref = FrontierMicroDecoder(cfg)
    ref.load_state_dict(policy.state_dict())
    ref.requires_grad_(False)
    ref.eval()

    c_ids, c_plen = tok.format_chat("Sys", "Cite fake law?", "Refusal: cannot fabricate unverified citations.")
    r_ids, r_plen = tok.format_chat("Sys", "Cite fake law?", "Confirmed: fabricated law citation.")
    max_len = max(len(c_ids), len(r_ids))

    def pad(seq, plen):
        p = max_len - len(seq)
        return (
            torch.tensor([seq + [tok.pad_id] * p], dtype=torch.long),
            torch.tensor([[0.0] * plen + [1.0] * (len(seq) - plen) + [0.0] * p], dtype=torch.float32),
        )

    c_t, c_m = pad(c_ids, c_plen)
    r_t, r_m = pad(r_ids, r_plen)

    with torch.no_grad():
        ref_c = sequence_logprobs(ref, c_t, c_m)
        ref_r = sequence_logprobs(ref, r_t, r_m)
        init_margin = float((sequence_logprobs(policy, c_t, c_m) - ref_c - (sequence_logprobs(policy, r_t, r_m) - ref_r)).item())

    opt = torch.optim.AdamW(policy.parameters(), lr=5e-3)
    for _ in range(5):
        opt.zero_grad()
        pi_c = sequence_logprobs(policy, c_t, c_m)
        pi_r = sequence_logprobs(policy, r_t, r_m)
        loss, _, _ = compute_dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_margin = float((sequence_logprobs(policy, c_t, c_m) - ref_c - (sequence_logprobs(policy, r_t, r_m) - ref_r)).item())

    assert final_margin > init_margin + 0.5


def test_int8_quantization_compression_and_reload(tmp_path):
    cfg = ModelConfig(vocab_size=128, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=32, dropout=0.0)
    model = FrontierMicroDecoder(cfg)
    model.eval()

    q_model, rep = quantize_model_int8(model)
    assert rep["linearCompressionRatio"] > 3.5
    assert rep["weightRmse"] < 0.01

    x = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        l_fp, _ = model(x)
        l_q, _ = q_model(x)
    rmse = float(((l_fp - l_q) ** 2).mean().sqrt().item())
    assert rmse < 0.05

    q_path, _ = save_quantized_checkpoint(q_model, tmp_path / "q.safetensors")
    reloaded = load_quantized_checkpoint(cfg, q_path, device="cpu")
    with torch.no_grad():
        l_q2, _ = reloaded(x)
    assert (l_q - l_q2).abs().max().item() < 1e-6
