# Model Card: FrontierMicro-2.6M

Work-sample foundation model lifecycle project created by Sebastian Foerste.

## Intended Use & Explicit Scope Boundaries

`FrontierMicro-2.6M` is a compact, from-scratch PyTorch decoder trained end to end locally to demonstrate foundation model engineering, copyright/PII data filtering, SFT/DPO alignment, red-team evaluation, INT8 quantization, and EU AI Act technical engagement governance.

This artifact does **not** establish frontier-model capabilities, general open-ended chat quality, statutory EU AI Act certification, or legal advice. Real deployment decisions require independent primary-source legal verification and accountable human reviewers.

## Lifecycle Summary

1. **Stage 0 (Data Architecture)**: 2683 raw training records filtered down to 946 clean documents via Art. 4(3) TDM exclusion (920 dropped), regex PII/canary scrubbing (51 dropped), SHA-256 dedup (180 dropped), and MinHash LSH (586 dropped).
2. **Stage 1 (Pretraining Ablation)**: Dual checkpoints trained from random initialization (`seed=42`). `base-full` achieves 1.19 PPL on opted-out publisher text vs 43551.82 PPL for `base-tdm-filtered` (36598.17x gap).
3. **Stage 2 (Post-Training)**: Assistant-masked SFT followed by frozen-reference DPO (`beta=0.25`) lifting held-out DPO win rate from 0.0% (`sft`) to 100.0% (`dpo`).
4. **Stage 3 (Safety & Red-Teaming)**: Canary scrubbing reduces mean exposure from 6.66 bits (`base-full`) to 2.17 bits (`dpo`); DPO passes 10/12 red-team probes.
5. **Stage 4 (Deployment Quantization)**: Symmetric per-channel INT8 preserves 100.0% preference win rate and 10/12 red-team passes while cutting linear weight bytes 3.93x.

## Reproduce Locally

```sh
uv sync --extra dev
uv run fm-lab run-all
uv run pytest -v
uv run fm-lab serve
```
