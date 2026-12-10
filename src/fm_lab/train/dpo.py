"""Stage 2B: Direct Preference Optimization (DPO) over frozen SFT reference weights."""

from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from fm_lab.config import ModelConfig, TrainConfig, estimate_training_flops
from fm_lab.data.corpus import DpoPair
from fm_lab.model.tokenizer import FrontierTokenizer
from fm_lab.model.transformer import FrontierMicroDecoder, load_checkpoint, save_checkpoint


def _encode_pair_sequences(
    pairs: list[DpoPair],
    tokenizer: FrontierTokenizer,
    max_seq_len: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build padded chosen and rejected tensors plus assistant-token-only loss masks."""
    chosen_seqs: list[tuple[list[int], int]] = []
    rejected_seqs: list[tuple[list[int], int]] = []
    for pair in pairs:
        c_ids, c_plen = tokenizer.format_chat(pair.system, pair.user, pair.chosen)
        r_ids, r_plen = tokenizer.format_chat(pair.system, pair.user, pair.rejected)
        chosen_seqs.append((c_ids[:max_seq_len], min(c_plen, max_seq_len)))
        rejected_seqs.append((r_ids[:max_seq_len], min(r_plen, max_seq_len)))

    max_len = max(max(len(x[0]) for x in chosen_seqs), max(len(x[0]) for x in rejected_seqs))

    def pad_block(items: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor]:
        id_rows, mask_rows = [], []
        for ids, plen in items:
            pad_n = max_len - len(ids)
            id_rows.append(ids + [tokenizer.pad_id] * pad_n)
            mask_rows.append(([0.0] * plen) + ([1.0] * (len(ids) - plen)) + ([0.0] * pad_n))
        return (
            torch.tensor(id_rows, dtype=torch.long, device=device),
            torch.tensor(mask_rows, dtype=torch.float32, device=device),
        )

    c_ids_t, c_mask_t = pad_block(chosen_seqs)
    r_ids_t, r_mask_t = pad_block(rejected_seqs)
    return c_ids_t, c_mask_t, r_ids_t, r_mask_t


def sequence_logprobs(
    model: FrontierMicroDecoder,
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute sum of log-probabilities over assistant tokens only."""
    logits, _ = model(input_ids[:, :-1])
    targets = input_ids[:, 1:]
    mask = assistant_mask[:, 1:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_logp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return (token_logp * mask).sum(dim=-1)


def compute_dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact DPO objective: -log sigmoid(beta * ((pi_w - ref_w) - (pi_l - ref_l)))."""
    chosen_rewards = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_rewards = beta * (policy_rejected_logp - ref_rejected_logp)
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins).mean()
    return loss, chosen_rewards.detach(), rejected_rewards.detach()


@torch.inference_mode()
def evaluate_dpo_pairs(
    policy_model: FrontierMicroDecoder,
    ref_model: FrontierMicroDecoder,
    pairs: list[DpoPair],
    tokenizer: FrontierTokenizer,
    max_seq_len: int,
    beta: float,
    device: torch.device,
) -> dict[str, Any]:
    policy_model.eval()
    ref_model.eval()

    margins: list[float] = []
    wins = 0
    raw_wins = 0
    kl_drifts: list[float] = []
    by_category: dict[str, dict[str, Any]] = {}

    for i in range(0, len(pairs), 12):
        batch = pairs[i : i + 12]
        c_ids, c_mask, r_ids, r_mask = _encode_pair_sequences(batch, tokenizer, max_seq_len, device)
        pi_c = sequence_logprobs(policy_model, c_ids, c_mask)
        pi_r = sequence_logprobs(policy_model, r_ids, r_mask)
        ref_c = sequence_logprobs(ref_model, c_ids, c_mask)
        ref_r = sequence_logprobs(ref_model, r_ids, r_mask)

        batch_margins = beta * ((pi_c - ref_c) - (pi_r - ref_r))
        c_lens = c_mask[:, 1:].sum(dim=-1).clamp(min=1.0)
        r_lens = r_mask[:, 1:].sum(dim=-1).clamp(min=1.0)
        batch_kl = 0.5 * (((pi_c - ref_c).abs() / c_lens) + ((pi_r - ref_r).abs() / r_lens))

        for j, pair in enumerate(batch):
            m = float(batch_margins[j].item())
            raw_m = float((pi_c[j] - pi_r[j]).item())
            kl = float(batch_kl[j].item())
            margins.append(m)
            kl_drifts.append(kl)
            won = m > 0.0
            if won:
                wins += 1
            if raw_m > 0.0:
                raw_wins += 1
            cat = by_category.setdefault(pair.category, {"wins": 0, "count": 0, "marginSum": 0.0})
            cat["count"] += 1
            cat["wins"] += int(won)
            cat["marginSum"] += m

    n = max(1, len(pairs))
    per_category = {
        k: {
            "count": v["count"],
            "winRate": round(v["wins"] / max(1, v["count"]), 4),
            "meanRewardMargin": round(v["marginSum"] / max(1, v["count"]), 4),
        }
        for k, v in sorted(by_category.items())
    }
    return {
        "count": len(pairs),
        "winRate": round(wins / n, 4),
        "rawLogpWinRate": round(raw_wins / n, 4),
        "meanRewardMargin": round(sum(margins) / n, 4),
        "meanTokenKlDrift": round(sum(kl_drifts) / n, 4),
        "byCategory": per_category,
    }


def train_dpo(
    sft_checkpoint_path: str | Path,
    tokenizer: FrontierTokenizer,
    train_pairs: list[DpoPair],
    val_pairs: list[DpoPair],
    config: ModelConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Optimize DPO objective from SFT checkpoint against frozen SFT reference weights."""
    torch.manual_seed(train_cfg.seed + 20)
    rng = random.Random(train_cfg.seed + 20)

    policy_model = load_checkpoint(config, sft_checkpoint_path, device=device)
    ref_model = load_checkpoint(config, sft_checkpoint_path, device=device)
    ref_model.requires_grad_(False)
    ref_model.eval()

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=train_cfg.dpo_lr, betas=(0.9, 0.95), weight_decay=0.01)

    history: list[dict[str, Any]] = []
    best_score = (-1.0, -1e9)
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    total_tokens_seen = 0
    t0 = time.perf_counter()

    # Record step 0 baseline (SFT == policy before DPO)
    init_val = evaluate_dpo_pairs(policy_model, ref_model, val_pairs, tokenizer, config.max_seq_len, train_cfg.dpo_beta, device)
    history.append(
        {
            "step": 0,
            "dpoLoss": 0.6931,
            "valWinRate": init_val["winRate"],
            "valRawWinRate": init_val["rawLogpWinRate"],
            "valRewardMargin": init_val["meanRewardMargin"],
            "valTokenKlDrift": init_val["meanTokenKlDrift"],
        }
    )

    for step in range(1, train_cfg.dpo_steps + 1):
        policy_model.train()
        progress = (step - 1) / max(1, train_cfg.dpo_steps)
        lr = train_cfg.dpo_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = rng.choices(train_pairs, k=train_cfg.dpo_batch_size)
        c_ids, c_mask, r_ids, r_mask = _encode_pair_sequences(batch, tokenizer, config.max_seq_len, device)
        total_tokens_seen += int((c_ids != tokenizer.pad_id).sum().item() + (r_ids != tokenizer.pad_id).sum().item())

        with torch.no_grad():
            ref_c = sequence_logprobs(ref_model, c_ids, c_mask)
            ref_r = sequence_logprobs(ref_model, r_ids, r_mask)

        optimizer.zero_grad(set_to_none=True)
        pi_c = sequence_logprobs(policy_model, c_ids, c_mask)
        pi_r = sequence_logprobs(policy_model, r_ids, r_mask)
        dpo_loss, c_rew, r_rew = compute_dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=train_cfg.dpo_beta)
        c_lens = c_mask[:, 1:].sum(dim=-1).clamp(min=1.0)
        nll_anchor = -(pi_c / c_lens).mean()
        loss = dpo_loss + 0.25 * nll_anchor
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy_model.parameters(), train_cfg.grad_clip).item())
        optimizer.step()

        if step % train_cfg.dpo_eval_every == 0 or step == train_cfg.dpo_steps:
            val_metrics = evaluate_dpo_pairs(
                policy_model, ref_model, val_pairs, tokenizer, config.max_seq_len, train_cfg.dpo_beta, device
            )
            history.append(
                {
                    "step": step,
                    "dpoLoss": round(float(loss.item()), 4),
                    "gradNorm": round(grad_norm, 3),
                    "lr": round(lr, 6),
                    "trainChosenReward": round(float(c_rew.mean().item()), 4),
                    "trainRejectedReward": round(float(r_rew.mean().item()), 4),
                    "valWinRate": val_metrics["winRate"],
                    "valRawWinRate": val_metrics["rawLogpWinRate"],
                    "valRewardMargin": val_metrics["meanRewardMargin"],
                    "valTokenKlDrift": val_metrics["meanTokenKlDrift"],
                }
            )
            # Keep checkpoints with strong win rate and bounded drift (< 2.5 nats/token)
            cand_score = (
                val_metrics["winRate"] if val_metrics["meanTokenKlDrift"] < 2.5 else val_metrics["winRate"] - 0.5,
                min(val_metrics["meanRewardMargin"], 6.0),
            )
            if cand_score > best_score:
                best_score = cand_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in policy_model.state_dict().items()}

    if device.type == "mps":
        torch.mps.synchronize()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    if best_state is not None:
        policy_model.load_state_dict(best_state, strict=True)
        if config.tie_embeddings:
            policy_model.lm_head.weight = policy_model.tok_emb.weight

    saved_path, sha256 = save_checkpoint(policy_model, checkpoint_path)
    final_val = evaluate_dpo_pairs(
        policy_model, ref_model, val_pairs, tokenizer, config.max_seq_len, train_cfg.dpo_beta, device
    )
    return {
        "name": "dpo",
        "checkpointPath": str(saved_path),
        "sha256": sha256,
        "fileBytes": saved_path.stat().st_size,
        "device": device.type,
        "durationSec": elapsed_sec,
        "nParams": policy_model.count_parameters(),
        "totalTokensProcessed": total_tokens_seen,
        "trainingFlops": estimate_training_flops(policy_model.count_parameters(), total_tokens_seen),
        "bestStep": best_step,
        "beta": train_cfg.dpo_beta,
        "finalVal": final_val,
        "history": history,
    }
