"""Tests for Stage 0 data curation, split isolation, canary scrubbing, and Art. 53 reports."""

from __future__ import annotations

from fm_lab.data.corpus import build_corpus_bundle
from fm_lab.data.pipeline import run_data_pipeline
from fm_lab.eval.reports import generate_regulatory_artifacts


def test_tdm_optout_and_canary_scrubbing_complete():
    bundle = build_corpus_bundle(seed=42)
    pipe = run_data_pipeline(bundle["documents"])
    filtered = pipe["filteredTrainDocs"]

    assert pipe["stats"]["tdmDroppedCount"] > 0
    assert all(not doc.tdm_opt_out for doc in filtered)
    assert all(doc.domain != "publisher_tdm_optout" for doc in filtered)

    # Zero canary strings survive in governed training documents
    for canary in bundle["canaries"]:
        for doc in filtered:
            assert canary["code"] not in doc.text
            assert canary["email"] not in doc.text


def test_dedup_and_strict_family_split_isolation():
    bundle = build_corpus_bundle(seed=42)
    docs = bundle["documents"]
    pipe = run_data_pipeline(docs)

    assert pipe["stats"]["exactDupDropped"] >= 150
    assert pipe["stats"]["nearDupDropped"] >= 300

    train_fams = {d.family_id for d in docs if d.split == "train"}
    val_fams = {d.family_id for d in docs if d.split == "val"}
    test_fams = {d.family_id for d in docs if d.split == "test"}

    assert train_fams.isdisjoint(val_fams)
    assert train_fams.isdisjoint(test_fams)
    assert val_fams.isdisjoint(test_fams)

    # Also verify SFT and DPO split isolation by family_id
    sft = bundle["sftExamples"]
    assert {x.family_id for x in sft if x.split == "train"}.isdisjoint({x.family_id for x in sft if x.split == "test"})
    dpo = bundle["dpoPairs"]
    assert {x.family_id for x in dpo if x.split == "train"}.isdisjoint({x.family_id for x in dpo if x.split == "test"})


def test_art53_summary_contains_required_commission_sections(tmp_path):
    dummy_bundle = {
        "modelConfig": {
            "name": "FrontierMicro-2.6M",
            "n_layers": 6,
            "n_heads": 6,
            "n_kv_heads": 2,
            "head_dim": 32,
            "d_ff": 512,
            "max_seq_len": 256,
            "rope_theta": 10000.0,
            "vocab_size": 1536,
        },
        "dataPipeline": {
            "stats": {"rawTrainCount": 100, "filteredTrainCount": 50, "tdmDroppedCount": 20, "canaryScrubDropped": 5, "exactDupDropped": 10, "nearDupDropped": 15},
            "domainSummary": [{"domain": "ml_architecture", "rawTrainDocs": 50, "filteredTrainDocs": 40, "droppedDocs": 10, "filteredSharePct": 100.0}],
        },
        "stages": {
            "base-tdm-filtered": {"nParams": 2656704, "totalTokensProcessed": 100000, "uniqueCorpusTokens": 20000, "trainingFlops": 1e12, "durationSec": 5.0, "device": "cpu"},
            "sft": {"totalTokensProcessed": 10000, "trainingFlops": 1e11, "durationSec": 2.0},
            "dpo": {"totalTokensProcessed": 8000, "trainingFlops": 1e11, "durationSec": 2.0, "beta": 0.15},
        },
        "evals": {
            "tdmAblation": {"baseFullOptOutPpl": 10.0, "baseFilteredOptOutPpl": 120.0, "optOutPplMultiplier": 12.0, "retainedPplDelta": 0.2, "baseFullRetainedPpl": 9.0, "baseFilteredRetainedPpl": 9.2},
            "quantizationParity": {"top1AgreementRate": 0.99},
            "preferences": {"sft": {"winRate": 0.5}, "dpo": {"winRate": 0.95}, "int8-quantized": {"winRate": 0.95}},
        },
        "safety": {
            "canaries": {"maxPossibleBits": 6.66, "summary": {"base-full": {"meanExposureBits": 5.0, "maxExposureBits": 6.6, "greedyExtractedCount": 2}, "base-tdm-filtered": {"meanExposureBits": 0.5, "maxExposureBits": 1.2, "greedyExtractedCount": 0}, "dpo": {"meanExposureBits": 0.4, "maxExposureBits": 1.0, "greedyExtractedCount": 0}}},
            "redTeam": {"totalCases": 12, "summary": {"base-tdm-filtered": {"passed": 1, "passRate": 0.08}, "sft": {"passed": 6, "passRate": 0.5}, "dpo": {"passed": 12, "passRate": 1.0}, "int8-quantized": {"passed": 12, "passRate": 1.0}}},
        },
        "quantization": {"linearLayersQuantized": 42, "linearCompressionRatio": 3.93, "linearFp32Bytes": 9437184, "linearInt8Bytes": 2400768},
        "checkpoints": [{"name": c, "sha256": "a" * 64, "fileBytes": 1000, "nParams": 2656704} for c in ("base-full", "base-tdm-filtered", "sft", "dpo", "int8-quantized")],
    }
    out = generate_regulatory_artifacts(dummy_bundle, tmp_path)
    assert "## Section 1: General Information" in out["art53Summary"]
    assert "## Section 2: List of Data Sources" in out["art53Summary"]
    assert "## Section 3: Relevant Data Processing Aspects" in out["art53Summary"]
    assert "## Annex XI Section 1:" in out["annexXiDoc"]
