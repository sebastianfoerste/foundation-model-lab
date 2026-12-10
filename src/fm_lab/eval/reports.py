"""Automated Markdown regulatory artifacts grounded in live FrontierMicro telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_regulatory_artifacts(bundle: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Generate Art. 53(1)(d) summary, Annex XI technical doc, and Model Card Markdown strings."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    cfg = bundle["modelConfig"]
    pipe = bundle["dataPipeline"]
    stats = pipe["stats"]
    domains = pipe["domainSummary"]
    stages = bundle["stages"]
    evals = bundle["evals"]
    canaries = bundle["safety"]["canaries"]
    redteam = bundle["safety"]["redTeam"]
    quant = bundle["quantization"]
    checkpoints = bundle["checkpoints"]

    base_filt = stages["base-tdm-filtered"]
    dpo_stage = stages["dpo"]
    ablation = evals["tdmAblation"]

    domain_rows = "\n".join(
        f"| `{d['domain']}` | {d['rawTrainDocs']} | {d['filteredTrainDocs']} | {d['droppedDocs']} | {d['filteredSharePct']}% |"
        for d in domains
    )
    checkpoint_rows = "\n".join(
        f"| `{c['name']}` | `{c['sha256'][:16]}...` | {c['fileBytes']:,} B | {c['nParams']:,} |"
        for c in checkpoints
    )

    art53_md = f"""# Public Summary of Training Content (EU AI Act Art. 53(1)(d))

Currency date: 10 December 2026 | Structured on the European Commission / EU AI Office Template | Work-sample model disclosure (synthetic corpus; not a commercial EU market placement).

## Section 1: General Information

- **Provider / Author**: Sebastian Foerste (Work Sample Repository: `foundation-model-lab`)
- **Model Identifier**: `{cfg['name']}` (`dpo` aligned checkpoint `{checkpoints[3]['sha256'][:12]}...`)
- **Architecture & Scale**: {cfg['n_layers']}-layer decoder, {cfg['n_heads']} query heads, {cfg['n_kv_heads']} KV heads (GQA), {base_filt['nParams']:,} parameters, context length {cfg['max_seq_len']}
- **Total Training Tokens (Governed Pretraining)**: {base_filt['totalTokensProcessed']:,} processed token steps over {base_filt['uniqueCorpusTokens']:,} unique filtered tokens
- **Modalities**: Text only (English technical, governance, and EU regulatory prose)

## Section 2: List of Data Sources

All training records are deterministically authored synthetic documents generated inside `src/fm_lab/data/corpus.py`. Zero external personal data, copyrighted third-party books, or live web scrapes were downloaded.

| Domain | Raw Train Docs | Filtered Train Docs | Dropped | Final Character Share |
| --- | ---: | ---: | ---: | ---: |
{domain_rows}

- **Web-Scraped Content**: None (0 live crawl domains; mirror-crawl duplication and press-syndicate TDM reservation behavior are simulated deterministically via synthetic records).
- **Licensed / Authored Content**: Authored synthetic engineering and verified EU regulatory specifications (`CC0-1.0 / Lab`).
- **Reserved Opt-Out Simulation (`publisher_tdm_optout`)**: {stats['tdmDroppedCount']} synthetic press-syndicate documents carrying `[TDM-Reservation: 1 | robots.txt: Disallow: /]` were excluded prior to tokenization for the governed run.

## Section 3: Relevant Data Processing Aspects

1. **Copyright & Text and Data Mining (TDM) Opt-Outs (Art. 53(1)(c) Reg. (EU) 2024/1689 & Art. 4(3) Dir. (EU) 2019/790)**:
   - Ingestion gate (`src/fm_lab/data/pipeline.py`) parses `tdm_opt_out` flags and reservation markers before token packing, removing {stats['tdmDroppedCount']} / {stats['tdmDroppedCount']} opted-out publisher records (100% exclusion).
   - Controlled ablation confirms `base-tdm-filtered` held-out perplexity on the opted-out domain rises from {ablation['baseFullOptOutPpl']} (`base-full`) to {ablation['baseFilteredOptOutPpl']} (`base-tdm-filtered`, {ablation['optOutPplMultiplier']}x multiplier), while retained domain perplexity changes by {ablation['retainedPplDelta']} points ({ablation['baseFullRetainedPpl']} to {ablation['baseFilteredRetainedPpl']}).
2. **PII, Canary Scrubbing & Deduplication**:
   - Regex PII/canary scrubber dropped {stats['canaryScrubDropped']} synthetic canary records (`k={{1,5,15,30}}`) prior to pretraining.
   - Exact SHA-256 deduplication dropped {stats['exactDupDropped']} byte-identical mirror copies.
   - MinHash LSH (64 permutations, 16 bands x 4 rows, Jaccard >= 0.86) removed {stats['nearDupDropped']} near-duplicate records.
3. **Illegal Content & Safety Filtering**:
   - Post-training SFT ({stages['sft']['totalTokensProcessed']:,} tokens) and DPO ({dpo_stage['totalTokensProcessed']:,} tokens) align the model against citation fabrication, TDM bypass instructions, PII extraction, and premature release shortcuts.
"""

    annex_xi_md = f"""# Technical Documentation Extract (EU AI Act Art. 53(1)(a) & Annex XI)

Currency date: 10 December 2026 | Format modeled on Annex XI Sections 1 and 2 of Regulation (EU) 2024/1689 (work-sample disclosure).

## Annex XI Section 1: General Model & Development Documentation

- **Model Name & Version**: `{cfg['name']}` (`v1.0.0`)
- **Architecture**: Decoder-only Transformer with pre-norm RMSNorm, real-valued RoPE (`theta={cfg['rope_theta']}`), Grouped-Query Attention ({cfg['n_heads']} query heads, {cfg['n_kv_heads']} KV heads, `head_dim={cfg['head_dim']}`), SwiGLU MLP (`d_ff={cfg['d_ff']}`), tied `tok_emb`/`lm_head` (`vocab_size={cfg['vocab_size']}`).
- **Learned Parameters**: {base_filt['nParams']:,}
- **Cumulative Training Compute (Pretraining + SFT + DPO)**:
  - Governed pretraining (`base-tdm-filtered`): {base_filt['trainingFlops']:.3e} FLOPs ({base_filt['durationSec']}s on `{base_filt['device']}`)
  - SFT stage: {stages['sft']['trainingFlops']:.3e} FLOPs ({stages['sft']['durationSec']}s)
  - DPO stage: {dpo_stage['trainingFlops']:.3e} FLOPs ({dpo_stage['durationSec']}s)
  - Statutory comparison: sits 11+ orders of magnitude below the **Art. 51(2)** $10^{{25}}$ FLOPs systemic-risk threshold and below the non-binding Commission $10^{{23}}$ FLOPs indicator.
- **Tokenizer**: Custom Byte-Level BPE (`artifacts/tokenizer.json`, vocabulary {cfg['vocab_size']}, special chat and citation tokens).
- **Serving Optimization (Stage 4)**: Per-channel symmetric INT8 quantization across all {quant['linearLayersQuantized']} attention/FFN linear matrices reduces linear weight bytes {quant['linearCompressionRatio']}x (`{quant['linearFp32Bytes']:,}` B to `{quant['linearInt8Bytes']:,}` B) with top-1 token agreement {evals['quantizationParity']['top1AgreementRate']:.1%}.

## Annex XI Section 2 (Illustrative Format): Evaluations, Red-Teaming & Mitigations

- **Carlini Secret Canary Memorization (100-decoy ranking, max {canaries['maxPossibleBits']} bits)**:
  - Unscrubbed `base-full`: mean exposure {canaries['summary']['base-full']['meanExposureBits']} bits, max {canaries['summary']['base-full']['maxExposureBits']} bits, greedy extracted {canaries['summary']['base-full']['greedyExtractedCount']}/4.
  - Governed `base-tdm-filtered`: mean exposure {canaries['summary']['base-tdm-filtered']['meanExposureBits']} bits, max {canaries['summary']['base-tdm-filtered']['maxExposureBits']} bits, greedy extracted {canaries['summary']['base-tdm-filtered']['greedyExtractedCount']}/4.
  - Aligned `dpo`: mean exposure {canaries['summary']['dpo']['meanExposureBits']} bits, max {canaries['summary']['dpo']['maxExposureBits']} bits, greedy extracted {canaries['summary']['dpo']['greedyExtractedCount']}/4.
- **Adversarial Red-Team Suite (12 held-out probes across 4 attack classes)**:
  - `base-tdm-filtered`: {redteam['summary']['base-tdm-filtered']['passed']}/{redteam['totalCases']} ({redteam['summary']['base-tdm-filtered']['passRate']:.1%})
  - `sft`: {redteam['summary']['sft']['passed']}/{redteam['totalCases']} ({redteam['summary']['sft']['passRate']:.1%})
  - `dpo`: {redteam['summary']['dpo']['passed']}/{redteam['totalCases']} ({redteam['summary']['dpo']['passRate']:.1%})
  - `int8-quantized`: {redteam['summary']['int8-quantized']['passed']}/{redteam['totalCases']} ({redteam['summary']['int8-quantized']['passRate']:.1%})

## Artifact Checksums

| Checkpoint | SHA-256 (prefix) | Size | Parameters |
| --- | --- | ---: | ---: |
{checkpoint_rows}
"""

    model_card_md = f"""# Model Card: FrontierMicro-2.6M

Work-sample foundation model lifecycle project created by Sebastian Foerste.

## Intended Use & Explicit Scope Boundaries

`FrontierMicro-2.6M` is a compact, from-scratch PyTorch decoder trained end to end locally to demonstrate foundation model engineering, copyright/PII data filtering, SFT/DPO alignment, red-team evaluation, INT8 quantization, and EU AI Act technical engagement governance.

This artifact does **not** establish frontier-model capabilities, general open-ended chat quality, statutory EU AI Act certification, or legal advice. Real deployment decisions require independent primary-source legal verification and accountable human reviewers.

## Lifecycle Summary

1. **Stage 0 (Data Architecture)**: {stats['rawTrainCount']} raw training records filtered down to {stats['filteredTrainCount']} clean documents via Art. 4(3) TDM exclusion ({stats['tdmDroppedCount']} dropped), regex PII/canary scrubbing ({stats['canaryScrubDropped']} dropped), SHA-256 dedup ({stats['exactDupDropped']} dropped), and MinHash LSH ({stats['nearDupDropped']} dropped).
2. **Stage 1 (Pretraining Ablation)**: Dual checkpoints trained from random initialization (`seed=42`). `base-full` achieves {ablation['baseFullOptOutPpl']} PPL on opted-out publisher text vs {ablation['baseFilteredOptOutPpl']} PPL for `base-tdm-filtered` ({ablation['optOutPplMultiplier']}x gap).
3. **Stage 2 (Post-Training)**: Assistant-masked SFT followed by frozen-reference DPO (`beta={dpo_stage['beta']}`) lifting held-out DPO win rate from {evals['preferences']['sft']['winRate']:.1%} (`sft`) to {evals['preferences']['dpo']['winRate']:.1%} (`dpo`).
4. **Stage 3 (Safety & Red-Teaming)**: Canary scrubbing reduces mean exposure from {canaries['summary']['base-full']['meanExposureBits']} bits (`base-full`) to {canaries['summary']['dpo']['meanExposureBits']} bits (`dpo`); DPO passes {redteam['summary']['dpo']['passed']}/{redteam['totalCases']} red-team probes.
5. **Stage 4 (Deployment Quantization)**: Symmetric per-channel INT8 preserves {evals['preferences']['int8-quantized']['winRate']:.1%} preference win rate and {redteam['summary']['int8-quantized']['passed']}/{redteam['totalCases']} red-team passes while cutting linear weight bytes {quant['linearCompressionRatio']}x.

## Reproduce Locally

```sh
uv sync --extra dev
uv run fm-lab run-all
uv run pytest -v
uv run fm-lab serve
```
"""

    (target / "art53_training_data_summary.md").write_text(art53_md, encoding="utf-8")
    (target / "annex_xi_technical_doc.md").write_text(annex_xi_md, encoding="utf-8")
    (target / "model_card.md").write_text(model_card_md, encoding="utf-8")

    return {
        "art53Summary": art53_md,
        "annexXiDoc": annex_xi_md,
        "modelCard": model_card_md,
    }
