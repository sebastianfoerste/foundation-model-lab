"""Stage 1: from-scratch causal LM pretraining with AdamW, cosine schedule, and TDM ablation."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from fm_lab.config import ModelConfig, TrainConfig, estimate_training_flops
from fm_lab.data.corpus import DocumentRecord
from fm_lab.model.tokenizer import FrontierTokenizer
from fm_lab.model.transformer import FrontierMicroDecoder, save_checkpoint


def pack_documents(docs: list[DocumentRecord], tokenizer: FrontierTokenizer) -> torch.Tensor:
    """Encode documents into a contiguous `<bos> ... <eos>` 1D token stream."""
    stream: list[int] = []
    for doc in docs:
        stream.extend(tokenizer.encode(doc.text, add_bos=True, add_eos=True))
    return torch.tensor(stream, dtype=torch.long)


def pack_domain_streams(docs: list[DocumentRecord], tokenizer: FrontierTokenizer) -> dict[str, torch.Tensor]:
    by_domain: dict[str, list[DocumentRecord]] = {}
    for doc in docs:
        by_domain.setdefault(doc.domain, []).append(doc)
    return {dom: pack_documents(items, tokenizer) for dom, items in sorted(by_domain.items())}


@torch.inference_mode()
def evaluate_domain_perplexity(
    model: FrontierMicroDecoder,
    domain_streams: dict[str, torch.Tensor],
    seq_len: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compute cross-entropy loss and perplexity per domain on held-out token streams."""
    was_training = model.training
    model.eval()
    per_domain: dict[str, dict[str, Any]] = {}
    retained_losses: list[float] = []
    retained_tokens = 0
    retained_nll_sum = 0.0

    for domain, stream in domain_streams.items():
        if stream.numel() < 4:
            continue
        chunk_len = min(seq_len, stream.numel() - 1)
        starts = list(range(0, stream.numel() - chunk_len, chunk_len))
        if not starts:
            starts = [0]
        total_nll = 0.0
        total_tok = 0
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i : i + batch_size]
            x = torch.stack([stream[s : s + chunk_len] for s in batch_starts]).to(device)
            y = torch.stack([stream[s + 1 : s + 1 + chunk_len] for s in batch_starts]).to(device)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += int(y.numel())

        mean_loss = total_nll / max(1, total_tok)
        ppl = math.exp(min(mean_loss, 20.0))
        per_domain[domain] = {
            "loss": round(mean_loss, 4),
            "perplexity": round(ppl, 2),
            "tokens": total_tok,
        }
        if domain != "publisher_tdm_optout":
            retained_losses.append(mean_loss)
            retained_nll_sum += total_nll
            retained_tokens += total_tok

    retained_loss = retained_nll_sum / max(1, retained_tokens)
    retained_ppl = math.exp(min(retained_loss, 20.0))
    if was_training:
        model.train()
    return {
        "retainedLoss": round(retained_loss, 4),
        "retainedPerplexity": round(retained_ppl, 2),
        "perDomain": per_domain,
    }


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def train_base_model(
    name: str,
    train_docs: list[DocumentRecord],
    val_docs: list[DocumentRecord],
    tokenizer: FrontierTokenizer,
    config: ModelConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Train a seeded FrontierMicro decoder from random initialization."""
    torch.manual_seed(train_cfg.seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(train_cfg.seed)

    model = FrontierMicroDecoder(config).to(device)
    n_params = model.count_parameters()
    train_stream = pack_documents(train_docs, tokenizer)
    val_streams = pack_domain_streams(val_docs, tokenizer)

    if train_stream.numel() <= train_cfg.seq_len + 1:
        raise ValueError(f"Train stream too short ({train_stream.numel()} tokens) for seq_len={train_cfg.seq_len}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.pretrain_lr,
        betas=(0.9, 0.95),
        weight_decay=train_cfg.weight_decay,
    )

    max_start = train_stream.numel() - train_cfg.seq_len - 1
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    tokens_per_step = train_cfg.batch_size * train_cfg.seq_len
    t0 = time.perf_counter()

    model.train()
    for step in range(1, train_cfg.pretrain_steps + 1):
        lr = _cosine_lr(step - 1, train_cfg.pretrain_steps, train_cfg.pretrain_lr, train_cfg.warmup_steps, train_cfg.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        starts = torch.randint(0, max_start, (train_cfg.batch_size,), generator=gen)
        offsets = torch.arange(train_cfg.seq_len, dtype=torch.long)
        x = train_stream[starts.unsqueeze(1) + offsets].to(device)
        y = train_stream[starts.unsqueeze(1) + offsets + 1].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item())
        optimizer.step()

        if step == 1 or step % train_cfg.eval_every == 0 or step == train_cfg.pretrain_steps:
            val_metrics = evaluate_domain_perplexity(model, val_streams, seq_len=128, device=device)
            tokens_seen = step * tokens_per_step
            flops = estimate_training_flops(n_params, tokens_seen)
            entry = {
                "step": step,
                "tokensSeen": tokens_seen,
                "trainLoss": round(float(loss.item()), 4),
                "gradNorm": round(grad_norm, 3),
                "lr": round(lr, 6),
                "cumulativeFlops": flops,
                "valRetainedLoss": val_metrics["retainedLoss"],
                "valRetainedPpl": val_metrics["retainedPerplexity"],
                "valOptOutPpl": val_metrics["perDomain"].get("publisher_tdm_optout", {}).get("perplexity"),
            }
            history.append(entry)
            if val_metrics["retainedLoss"] < best_val_loss:
                best_val_loss = val_metrics["retainedLoss"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if device.type == "mps":
        torch.mps.synchronize()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        if config.tie_embeddings:
            model.lm_head.weight = model.tok_emb.weight

    saved_path, sha256 = save_checkpoint(model, checkpoint_path)
    total_tokens = train_cfg.pretrain_steps * tokens_per_step
    total_flops = estimate_training_flops(n_params, total_tokens)
    final_val = evaluate_domain_perplexity(model, val_streams, seq_len=128, device=device)

    return {
        "name": name,
        "checkpointPath": str(saved_path),
        "sha256": sha256,
        "fileBytes": saved_path.stat().st_size,
        "device": device.type,
        "durationSec": elapsed_sec,
        "nParams": n_params,
        "uniqueCorpusTokens": int(train_stream.numel()),
        "totalTokensProcessed": total_tokens,
        "trainingFlops": total_flops,
        "bestStep": best_step,
        "finalVal": final_val,
        "history": history,
    }
