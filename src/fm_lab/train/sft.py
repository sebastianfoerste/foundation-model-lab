"""Stage 2A: Supervised Fine-Tuning (SFT) with strict assistant-only loss masking."""

from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from fm_lab.config import ModelConfig, TrainConfig, estimate_training_flops
from fm_lab.data.corpus import SftExample
from fm_lab.model.tokenizer import FrontierTokenizer
from fm_lab.model.transformer import load_checkpoint, save_checkpoint


def build_sft_batch(
    examples: list[SftExample],
    tokenizer: FrontierTokenizer,
    max_seq_len: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode examples and mask system/user/padding tokens with -100 so only assistant tokens train."""
    encoded: list[tuple[list[int], int]] = []
    for ex in examples:
        ids, prompt_len = tokenizer.format_chat(ex.system, ex.user, ex.assistant)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
        encoded.append((ids, min(prompt_len, len(ids))))

    batch_len = max(len(ids) for ids, _ in encoded)
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    for ids, prompt_len in encoded:
        pad_n = batch_len - len(ids)
        inp = ids + [tokenizer.pad_id] * pad_n
        lbl = ([-100] * prompt_len) + ids[prompt_len:] + ([-100] * pad_n)
        input_rows.append(inp)
        label_rows.append(lbl)

    return (
        torch.tensor(input_rows, dtype=torch.long, device=device),
        torch.tensor(label_rows, dtype=torch.long, device=device),
    )


@torch.inference_mode()
def evaluate_sft_loss(
    model: torch.nn.Module,
    val_examples: list[SftExample],
    tokenizer: FrontierTokenizer,
    max_seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for i in range(0, len(val_examples), 16):
        batch = val_examples[i : i + 16]
        inp, lbl = build_sft_batch(batch, tokenizer, max_seq_len, device=device)
        logits, _ = model(inp[:, :-1])
        targets = lbl[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
        total_nll += float(loss.item())
        total_tok += int((targets != -100).sum().item())
    mean_loss = total_nll / max(1, total_tok)
    return {
        "valAssistantLoss": round(mean_loss, 4),
        "valAssistantPpl": round(math.exp(min(mean_loss, 20.0)), 2),
        "assistantTokens": total_tok,
    }


def train_sft(
    base_checkpoint_path: str | Path,
    tokenizer: FrontierTokenizer,
    train_examples: list[SftExample],
    val_examples: list[SftExample],
    config: ModelConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Fine-tune `base-tdm-filtered` on instruction pairs using assistant-only loss masking."""
    torch.manual_seed(train_cfg.seed + 10)
    rng = random.Random(train_cfg.seed + 10)

    model = load_checkpoint(config, base_checkpoint_path, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.sft_lr, betas=(0.9, 0.95), weight_decay=0.05)

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    total_tokens_seen = 0
    t0 = time.perf_counter()

    for step in range(1, train_cfg.sft_steps + 1):
        model.train()
        progress = (step - 1) / max(1, train_cfg.sft_steps)
        lr = train_cfg.sft_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = rng.choices(train_examples, k=train_cfg.sft_batch_size)
        inp, lbl = build_sft_batch(batch, tokenizer, config.max_seq_len, device=device)
        total_tokens_seen += int((inp != tokenizer.pad_id).sum().item())

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(inp[:, :-1])
        targets = lbl[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item())
        optimizer.step()

        if step == 1 or step % train_cfg.sft_eval_every == 0 or step == train_cfg.sft_steps:
            val_metrics = evaluate_sft_loss(model, val_examples, tokenizer, config.max_seq_len, device)
            history.append(
                {
                    "step": step,
                    "trainLoss": round(float(loss.item()), 4),
                    "gradNorm": round(grad_norm, 3),
                    "lr": round(lr, 6),
                    **val_metrics,
                }
            )
            if val_metrics["valAssistantLoss"] < best_val:
                best_val = val_metrics["valAssistantLoss"]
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
    final_val = evaluate_sft_loss(model, val_examples, tokenizer, config.max_seq_len, device)
    return {
        "name": "sft",
        "checkpointPath": str(saved_path),
        "sha256": sha256,
        "fileBytes": saved_path.stat().st_size,
        "device": device.type,
        "durationSec": elapsed_sec,
        "nParams": model.count_parameters(),
        "totalTokensProcessed": total_tokens_seen,
        "trainingFlops": estimate_training_flops(model.count_parameters(), total_tokens_seen),
        "bestStep": best_step,
        "finalVal": final_val,
        "history": history,
    }
