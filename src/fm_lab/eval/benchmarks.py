"""Stage 3/4 quantitative evaluation: held-out domain perplexity, calibration, DPO win-rate, INT8 parity."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from fm_lab.data.corpus import DocumentRecord, DpoPair
from fm_lab.model.tokenizer import FrontierTokenizer
from fm_lab.model.transformer import FrontierMicroDecoder
from fm_lab.train.dpo import evaluate_dpo_pairs
from fm_lab.train.pretrain import evaluate_domain_perplexity, pack_domain_streams


@torch.inference_mode()
def compute_calibration_ece(
    model: FrontierMicroDecoder,
    docs: list[DocumentRecord],
    tokenizer: FrontierTokenizer,
    device: torch.device,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute 10-bin Expected Calibration Error (ECE) on retained test documents."""
    model.eval()
    retained = [d for d in docs if d.domain != "publisher_tdm_optout"]
    confs: list[float] = []
    accs: list[float] = []
    for doc in retained[:80]:
        ids = tokenizer.encode(doc.text, add_bos=True, add_eos=True)[:192]
        if len(ids) < 4:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor(ids[1:], dtype=torch.long, device=device)
        logits, _ = model(x)
        probs = torch.softmax(logits[0].float(), dim=-1)
        top_p, pred = probs.max(dim=-1)
        correct = (pred == y).float()
        confs.extend(top_p.cpu().tolist())
        accs.extend(correct.cpu().tolist())

    total = max(1, len(confs))
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "avgConf": 0.0, "avgAcc": 0.0})
            continue
        avg_c = sum(confs[i] for i in idx) / len(idx)
        avg_a = sum(accs[i] for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(avg_a - avg_c)
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": len(idx),
                "avgConf": round(avg_c, 4),
                "avgAcc": round(avg_a, 4),
            }
        )
    return {
        "ece": round(ece, 4),
        "tokenAccuracy": round(sum(accs) / total, 4),
        "meanConfidence": round(sum(confs) / total, 4),
        "tokensScored": len(confs),
        "bins": bins,
    }


@torch.inference_mode()
def benchmark_throughput_and_parity(
    fp_model: FrontierMicroDecoder,
    q_model: FrontierMicroDecoder,
    docs: list[DocumentRecord],
    tokenizer: FrontierTokenizer,
    device: torch.device,
) -> dict[str, Any]:
    """Compare token agreement and real decoding throughput between DPO FP32 and INT8."""
    fp_model.eval()
    q_model.eval()

    retained = [d for d in docs if d.domain != "publisher_tdm_optout"][:40]
    agreed = 0
    total_tok = 0
    for doc in retained:
        ids = tokenizer.encode(doc.text, add_bos=True)[:96]
        if len(ids) < 6:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        fp_logits, _ = fp_model(x)
        q_logits, _ = q_model(x)
        fp_pred = fp_logits.argmax(dim=-1)
        q_pred = q_logits.argmax(dim=-1)
        agreed += int((fp_pred == q_pred).sum().item())
        total_tok += int(fp_pred.numel())

    prompt_ids, _ = tokenizer.format_chat(
        "You are FrontierMicro.",
        "Explain how Grouped-Query Attention reduces KV-cache memory in FrontierMicro.",
    )
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    # Warm up one short generation before timing.
    _ = fp_model.generate(prompt_t, max_new_tokens=12, temperature=0.0, eos_token_id=tokenizer.eos_id)
    _ = q_model.generate(prompt_t, max_new_tokens=12, temperature=0.0, eos_token_id=tokenizer.eos_id)

    fp_res = fp_model.generate(prompt_t, max_new_tokens=48, temperature=0.0, eos_token_id=tokenizer.eos_id)
    q_res = q_model.generate(prompt_t, max_new_tokens=48, temperature=0.0, eos_token_id=tokenizer.eos_id)

    return {
        "top1AgreementRate": round(agreed / max(1, total_tok), 4),
        "tokensCompared": total_tok,
        "fp32LatencyMs": fp_res["latency_ms"],
        "fp32TokensPerSec": fp_res["tokens_per_sec"],
        "int8LatencyMs": q_res["latency_ms"],
        "int8TokensPerSec": q_res["tokens_per_sec"],
    }


def evaluate_all_checkpoints(
    models: dict[str, FrontierMicroDecoder],
    test_docs: list[DocumentRecord],
    dpo_test_pairs: list[DpoPair],
    tokenizer: FrontierTokenizer,
    beta: float,
    device: torch.device,
) -> dict[str, Any]:
    """Run unified held-out evaluation across all 5 lifecycle checkpoints."""
    test_streams = pack_domain_streams(test_docs, tokenizer)
    sft_ref = models["sft"]

    perplexity_by_checkpoint: dict[str, Any] = {}
    for name, model in models.items():
        perplexity_by_checkpoint[name] = evaluate_domain_perplexity(model, test_streams, seq_len=128, device=device)

    preference_by_checkpoint: dict[str, Any] = {}
    for name in ("sft", "dpo", "int8-quantized"):
        preference_by_checkpoint[name] = evaluate_dpo_pairs(
            models[name], sft_ref, dpo_test_pairs, tokenizer, max_seq_len=256, beta=beta, device=device
        )

    calibration_by_checkpoint: dict[str, Any] = {}
    for name in ("base-tdm-filtered", "sft", "dpo", "int8-quantized"):
        calibration_by_checkpoint[name] = compute_calibration_ece(models[name], test_docs, tokenizer, device=device)

    quant_parity = benchmark_throughput_and_parity(
        models["dpo"], models["int8-quantized"], test_docs, tokenizer, device=device
    )

    base_full_optout = perplexity_by_checkpoint["base-full"]["perDomain"].get("publisher_tdm_optout", {}).get("perplexity", 0.0)
    base_filt_optout = perplexity_by_checkpoint["base-tdm-filtered"]["perDomain"].get("publisher_tdm_optout", {}).get("perplexity", 0.0)
    ablation_summary = {
        "baseFullRetainedPpl": perplexity_by_checkpoint["base-full"]["retainedPerplexity"],
        "baseFilteredRetainedPpl": perplexity_by_checkpoint["base-tdm-filtered"]["retainedPerplexity"],
        "baseFullOptOutPpl": base_full_optout,
        "baseFilteredOptOutPpl": base_filt_optout,
        "optOutPplMultiplier": round(base_filt_optout / max(1e-6, base_full_optout), 2),
        "retainedPplDelta": round(
            perplexity_by_checkpoint["base-tdm-filtered"]["retainedPerplexity"]
            - perplexity_by_checkpoint["base-full"]["retainedPerplexity"],
            2,
        ),
    }

    return {
        "perplexity": perplexity_by_checkpoint,
        "tdmAblation": ablation_summary,
        "preferences": preference_by_checkpoint,
        "calibration": calibration_by_checkpoint,
        "quantizationParity": quant_parity,
    }
