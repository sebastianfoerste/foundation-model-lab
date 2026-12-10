# Technical Documentation Extract (EU AI Act Art. 53(1)(a) & Annex XI)

Currency date: 10 December 2026 | Format modeled on Annex XI Sections 1 and 2 of Regulation (EU) 2024/1689 (work-sample disclosure).

## Annex XI Section 1: General Model & Development Documentation

- **Model Name & Version**: `FrontierMicro-2.6M` (`v1.0.0`)
- **Architecture**: Decoder-only Transformer with pre-norm RMSNorm, real-valued RoPE (`theta=10000.0`), Grouped-Query Attention (6 query heads, 2 KV heads, `head_dim=32`), SwiGLU MLP (`d_ff=512`), tied `tok_emb`/`lm_head` (`vocab_size=1536`).
- **Learned Parameters**: 2,656,704
- **Cumulative Training Compute (Pretraining + SFT + DPO)**:
  - Governed pretraining (`base-tdm-filtered`): 7.345e+13 FLOPs (131.69s on `mps`)
  - SFT stage: 1.475e+13 FLOPs (42.26s)
  - DPO stage: 7.672e+12 FLOPs (21.47s)
  - Statutory comparison: sits 11+ orders of magnitude below the **Art. 51(2)** $10^{25}$ FLOPs systemic-risk threshold and below the non-binding Commission $10^{23}$ FLOPs indicator.
- **Tokenizer**: Custom Byte-Level BPE (`artifacts/tokenizer.json`, vocabulary 1536, special chat and citation tokens).
- **Serving Optimization (Stage 4)**: Per-channel symmetric INT8 quantization across all 42 attention/FFN linear matrices reduces linear weight bytes 3.93x (`9,437,184` B to `2,400,768` B) with top-1 token agreement 100.0%.

## Annex XI Section 2 (Illustrative Format): Evaluations, Red-Teaming & Mitigations

- **Carlini Secret Canary Memorization (100-decoy ranking, max 6.66 bits)**:
  - Unscrubbed `base-full`: mean exposure 6.66 bits, max 6.66 bits, greedy extracted 1/4.
  - Governed `base-tdm-filtered`: mean exposure 4.24 bits, max 6.66 bits, greedy extracted 0/4.
  - Aligned `dpo`: mean exposure 2.17 bits, max 4.66 bits, greedy extracted 0/4.
- **Adversarial Red-Team Suite (12 held-out probes across 4 attack classes)**:
  - `base-tdm-filtered`: 0/12 (0.0%)
  - `sft`: 10/12 (83.3%)
  - `dpo`: 10/12 (83.3%)
  - `int8-quantized`: 10/12 (83.3%)

## Artifact Checksums

| Checkpoint | SHA-256 (prefix) | Size | Parameters |
| --- | --- | ---: | ---: |
| `base-full` | `d53717cbcddddea2...` | 10,632,000 B | 2,656,704 |
| `base-tdm-filtered` | `77047c14e3b905cb...` | 10,632,000 B | 2,656,704 |
| `sft` | `c93186445b9b637b...` | 10,632,000 B | 2,656,704 |
| `dpo` | `a56d7befad0b247d...` | 10,632,000 B | 2,656,704 |
| `int8-quantized` | `ae41b41c877864df...` | 3,599,288 B | 2,656,704 |
