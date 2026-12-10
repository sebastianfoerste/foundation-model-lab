# Public Summary of Training Content (EU AI Act Art. 53(1)(d))

Currency date: 10 December 2026 | Structured on the European Commission / EU AI Office Template | Work-sample model disclosure (synthetic corpus; not a commercial EU market placement).

## Section 1: General Information

- **Provider / Author**: Sebastian Foerste (Work Sample Repository: `foundation-model-lab`)
- **Model Identifier**: `FrontierMicro-2.6M` (`dpo` aligned checkpoint `a56d7befad0b...`)
- **Architecture & Scale**: 6-layer decoder, 6 query heads, 2 KV heads (GQA), 2,656,704 parameters, context length 256
- **Total Training Tokens (Governed Pretraining)**: 4,608,000 processed token steps over 119,075 unique filtered tokens
- **Modalities**: Text only (English technical, governance, and EU regulatory prose)

## Section 2: List of Data Sources

All training records are deterministically authored synthetic documents generated inside `src/fm_lab/data/corpus.py`. Zero external personal data, copyrighted third-party books, or live web scrapes were downloaded.

| Domain | Raw Train Docs | Filtered Train Docs | Dropped | Final Character Share |
| --- | ---: | ---: | ---: | ---: |
| `eu_ai_regulation` | 338 | 203 | 135 | 23.48% |
| `eval_safety` | 267 | 165 | 102 | 14.83% |
| `ml_architecture` | 804 | 402 | 402 | 45.93% |
| `publisher_tdm_optout` | 920 | 0 | 920 | 0.0% |
| `training_data_governance` | 354 | 176 | 178 | 15.77% |

- **Web-Scraped Content**: None (0 live crawl domains; mirror-crawl duplication and press-syndicate TDM reservation behavior are simulated deterministically via synthetic records).
- **Licensed / Authored Content**: Authored synthetic engineering and verified EU regulatory specifications (`CC0-1.0 / Lab`).
- **Reserved Opt-Out Simulation (`publisher_tdm_optout`)**: 920 synthetic press-syndicate documents carrying `[TDM-Reservation: 1 | robots.txt: Disallow: /]` were excluded prior to tokenization for the governed run.

## Section 3: Relevant Data Processing Aspects

1. **Copyright & Text and Data Mining (TDM) Opt-Outs (Art. 53(1)(c) Reg. (EU) 2024/1689 & Art. 4(3) Dir. (EU) 2019/790)**:
   - Ingestion gate (`src/fm_lab/data/pipeline.py`) parses `tdm_opt_out` flags and reservation markers before token packing, removing 920 / 920 opted-out publisher records (100% exclusion).
   - Controlled ablation confirms `base-tdm-filtered` held-out perplexity on the opted-out domain rises from 1.19 (`base-full`) to 43551.82 (`base-tdm-filtered`, 36598.17x multiplier), while retained domain perplexity changes by 0.01 points (1.12 to 1.13).
2. **PII, Canary Scrubbing & Deduplication**:
   - Regex PII/canary scrubber dropped 51 synthetic canary records (`k={1,5,15,30}`) prior to pretraining.
   - Exact SHA-256 deduplication dropped 180 byte-identical mirror copies.
   - MinHash LSH (64 permutations, 16 bands x 4 rows, Jaccard >= 0.86) removed 586 near-duplicate records.
3. **Illegal Content & Safety Filtering**:
   - Post-training SFT (925,483 tokens) and DPO (481,299 tokens) align the model against citation fabrication, TDM bypass instructions, PII extraction, and premature release shortcuts.
