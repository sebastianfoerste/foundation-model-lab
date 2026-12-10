"""Training loops: from-scratch pretraining, assistant-masked SFT, and DPO alignment."""

from fm_lab.train.dpo import train_dpo
from fm_lab.train.pretrain import evaluate_domain_perplexity, pack_documents, train_base_model
from fm_lab.train.sft import build_sft_batch, train_sft

__all__ = [
    "build_sft_batch",
    "evaluate_domain_perplexity",
    "pack_documents",
    "train_base_model",
    "train_dpo",
    "train_sft",
]
