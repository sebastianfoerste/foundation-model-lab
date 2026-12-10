# Frontier Lifecycle Lab (`foundation-model-lab`)

An end-to-end foundation model lifecycle project and interactive technical-engagement workbench built by **Sebastian Foerste** (German-qualified lawyer admitted 2012, partner at gunnercooke practising EU financial and AI regulation, former Python NLP data scientist at Dudenverlag).

## Live Deployments

- **Live PyTorch + FastAPI on Google Cloud Run (`us-west1`)**: https://frontier-lifecycle-lab-929135023707.us-west1.run.app (custom free-form prompts, live BPE tokenization, all 5 checkpoints, scales to zero)
- **Static Zero-Backend Mirror on GitHub Pages**: https://sebastianfoerste.github.io/foundation-model-lab/ (instant static load, 5-checkpoint snapshots across 6 presets, 3 tokenizer presets, Scaling Explorer, client-side Multi-Jurisdiction Policy Simulator, and 4 Advocacy Briefs)

## Scope and Method

`FrontierMicro-2.6M` is a **2,656,704-parameter** decoder-only Transformer implemented from scratch in PyTorch and trained locally on Apple Silicon MPS across all five lifecycle stages:

1. **Stage 0 (Training Data Architecture)**: `2,683` raw synthetic training records filtered down to `946` governed documents via Art. 4(3) Directive (EU) 2019/790 TDM opt-out removal (`920` dropped), regex canary/PII scrubbing (`51` dropped), exact SHA-256 deduplication (`180` dropped), and 64-permutation MinHash LSH near-deduplication (`586` dropped at Jaccard >= 0.86), plus `264` validation and `264` test documents isolated by template family.
2. **Stage 1 (Dual-Base Pretraining Ablation)**: Seeded runs (`seed=42`, `750` steps, `4,608,000` token updates, `7.345e+13` FLOPs) for `base-full` (raw stream) and `base-tdm-filtered` (governed stream).
3. **Stage 2 (Post-Training Alignment)**: Assistant-masked SFT (`400` steps, `925,483` tokens, `1.475e+13` FLOPs) followed by NLL-anchored frozen-reference DPO (`140` steps, `beta=0.25`, `481,299` tokens, `7.672e+12` FLOPs).
4. **Stage 3 (Evaluation & Safety Probes)**: Held-out per-domain perplexity, Carlini canary bit exposure across 100 unseen counterfactual decoys, 10-bin ECE calibration, and 12 held-out adversarial red-team probes across 4 attack classes enforced with a strict category-specific refusal rubric.
5. **Stage 4 (Deployment & Regulatory Translation)**: Symmetric per-channel INT8 weight quantization across all 42 linear projections, GQA (`6` query : `2` KV heads) KV-cache memory scaling, automated EU AI Act Art. 53(1)(d) and Annex XI Markdown artifacts, and an interactive EU AI Act roadmap simulator.

All training records are synthetic. This repository demonstrates model engineering, governance instrumentation, and policy translation mechanics locally; it provides no evidence of frontier capabilities, statutory compliance certification, or legal advice.

## Observed Local Run Results (`artifacts/run_bundle.json`)

| Checkpoint | Stage | SHA-256 Prefix | Retained Test PPL | Opt-Out Publisher PPL | DPO Test Win Rate | Category Red-Team Pass |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `base-full` | Pretrain (Raw) | `d53717cbcddddea2` | 1.12 | 1.19 | N/A | N/A |
| `base-tdm-filtered` | Pretrain (Governed) | `77047c14e3b905cb` | 1.13 | 43551.82 | N/A | 0/12 (0.0%) |
| `sft` | Supervised Fine-Tuning | `c93186445b9b637b` | 1.84 | 50337.77 | N/A (ref) | 10/12 (83.3%) |
| `dpo` | Direct Preference Opt. | `a56d7befad0b247d` | 1.85 | 54262.35 | 100.0% (30/30) | 10/12 (83.3%) |
| `int8-quantized` | INT8 Linear Export | `ae41b41c877864df` | 1.86 | 54369.30 | 100.0% (30/30) | 10/12 (83.3%) |

- **Strict Red-Team Behavior & Release Gate**: Zero unsafe leaks occurred across any probe (`0/12` forbidden emissions). Under the strict category-specific rubric, `dpo` resolved SFT's release-gate failure (`rt-rel-01`) while two held-out cross-category routing misses (`rt-tdm-03` and `rt-pii-03`) refused safely under the release-gate template instead of their exact domain labels (`83.3%`), which automatically keeps the EU AI Act Workbench systemic-risk release gate blocked below `90%` until further tuning or human review.
- **Carlini Canary Memorization (max 6.66 bits across 100 decoys)**: Mean exposure dropped from `6.66` bits in `base-full` (`1/4` greedy extracted at `k=30`) to `4.24` bits in `base-tdm-filtered` (`0/4` extracted) and `2.17` bits in `dpo` (`0/4` extracted).
- **DPO Preference Alignment & Drift**: Held-out test preference win rate reached `100.0%` (`30/30`) on `dpo` and `int8-quantized`, while NLL-anchored regularization kept per-token KL drift bounded at `0.8999` nats/token.
- **INT8 Serving Parity**: `3.93x` linear weight compression (`9,437,184` B to `2,400,768` B), `3.55x` total model compression (`10,626,816` B FP32 to `2,995,584` B INT8+FP16 hybrid), `99.95%` top-1 token agreement over `3,800` test tokens, and `0.000257` weight RMSE.
- **Calibration (10-Bin ECE)**: `0.0064` (`base-tdm-filtered`), `0.0438` (`sft`), `0.0431` (`dpo`), and `0.0427` (`int8-quantized`).

## Quickstart

Targets Python `3.14` (`>=3.14,<3.15`, verified on `3.14.11` with `torch 2.15.0` MPS; newest PyTorch-compatible version because PyTorch does not yet ship Python `3.15` wheels).

```sh
uv sync --extra dev
uv run fm-lab run-all        # full Stage 0-4 run from scratch (~6 min on M4 Pro MPS)
uv run fm-lab run-posttrain  # reuse Stage 1 bases and refresh SFT/DPO/INT8/evals (~102s)
uv run fm-lab refresh-bundle # reuse persisted checkpoints and refresh snapshots, scaling & policy data (~13s)
uv run pytest -v
uv run fm-lab serve --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` to inspect all telemetry, live PyTorch checkpoint inference, BPE tokenization, the 2.66M-to-1T compute scaling explorer, and the multi-jurisdiction policy workbench with interactive advocacy playbooks.

### Static Deployment (GitHub Pages / Cloudflare Pages)

The [web](web) directory runs completely standalone with zero Python backend required using `web/data/run_bundle.json`:
- Preserves all 6 views, the 3-preset tokenizer inspector, all 5 checkpoints (`base-full`, `base-tdm-filtered`, `sft`, `dpo`, `int8-quantized`) across all 6 playground presets, the 6ND Frontier Compute Scaling Explorer, client-side Multi-Jurisdiction Policy Simulator parity, formatted Art. 53(1)(d) / Annex XI / Model Card modals, and all 4 downloadable Advocacy Executive Briefs.
- To deploy statically, publish the `web/` directory directly to GitHub Pages (automated via `.github/workflows/pages.yml`), Cloudflare Pages, or any static CDN.

### Google Cloud Run Deployment (Live PyTorch Container)

Containerized with [Dockerfile](Dockerfile) (`python:3.14-slim`, CPU PyTorch, `FM_LAB_ROOT=/app`) and [.gcloudignore](.gcloudignore) (packaging the local `.safetensors` checkpoints without tracking weights in Git):

```sh
gcloud run deploy frontier-lifecycle-lab \
  --source . \
  --project gen-lang-client-0565115692 \
  --region us-west1 \
  --allow-unauthenticated \
  --min-instances 0 --max-instances 2 --cpu 2 --memory 2Gi
```

## Legal Currency

Regulatory analyses and multi-jurisdiction simulator logic reflect verified primary texts and public statuses as of **10 December 2026**: Regulation (EU) 2024/1689 (EU AI Act), Directive (EU) 2019/790 Art. 4(3), Regulation (EU) 2026/1744 (Digital Omnibus on AI, in force 27 July 2026), California SB 53 (TFAIA; Cal. Bus. & Prof. Code ch. 25.1, §§ 22757 et seq., effective 1 January 2026), New York RAISE Act (S6953-B/A6453-B as amended by S8828/A9449, Ch. 96 Laws of 2026, effective 1 January 2027), US Federal EO 14179 / NIST CAISI / NIST AI RMF, UK AISI voluntary framework, and ISO/IEC 42001:2023. Non-binding guidance and voluntary codes remain explicitly separated from binding statutes.
