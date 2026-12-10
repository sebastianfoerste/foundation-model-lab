"""Tests for multi-jurisdiction policy simulator, advocacy playbooks, scaling explorer, and bundle parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient

from fm_lab.config import ModelConfig, build_scaling_presets, estimate_architecture_scaling
from fm_lab.policy.engagement import build_advocacy_playbooks, simulate_roadmap_policy
from fm_lab.server import create_app


def _find_regime(sim: dict, regime_id: str) -> dict:
    for r in sim["jurisdictionMatrix"]["regimes"]:
        if r["id"] == regime_id:
            return r
    raise KeyError(regime_id)


def test_architecture_scaling_6nd_and_kv_reduction():
    cfg = ModelConfig()
    res = estimate_architecture_scaling(
        name="Test-70B",
        n_params=70_000_000_000,
        total_tokens=15_000_000_000_000,
        n_layers=80,
        n_heads=64,
        n_kv_heads=8,
        head_dim=128,
        context_length=131072,
    )
    assert math.isclose(res["trainingFlops"], 6 * 70_000_000_000 * 15_000_000_000_000)
    assert res["kvReductionFactor"] == 8.0
    assert res["crossesEuGuidance1e23"] is True
    assert res["crossesEuSystemic1e25"] is False
    assert res["crossesUsStateFrontier1e26"] is False

    presets = build_scaling_presets(cfg)
    assert len(presets) == 4
    assert [p["id"] for p in presets] == ["frontier-micro", "open-7b", "enterprise-70b", "frontier-450b"]
    assert presets[3]["crossesEuSystemic1e25"] is True
    assert presets[3]["crossesUsStateFrontier1e26"] is True


def test_multi_jurisdiction_revenue_and_compute_tiers():
    sim_high = simulate_roadmap_policy(
        training_flops_exp=26.4,
        open_weight=False,
        annual_revenue_over_500m=True,
    )
    assert _find_regime(sim_high, "eu_ai_act")["liveStatus"] == "Systemic Risk (Art. 53 + Art. 55)"
    assert _find_regime(sim_high, "california_sb53")["liveStatus"] == "Large Frontier Developer Duties"
    assert _find_regime(sim_high, "ny_raise_act")["liveStatus"] == "Large Frontier Developer (Effective 1 Jan 2027)"

    sim_low_rev = simulate_roadmap_policy(
        training_flops_exp=26.4,
        open_weight=True,
        annual_revenue_over_500m=False,
    )
    assert _find_regime(sim_low_rev, "eu_ai_act")["liveStatus"] == "Systemic Risk (Art. 53 + Art. 55)"
    assert _find_regime(sim_low_rev, "california_sb53")["liveStatus"] == "Frontier Developer Transparency"
    assert _find_regime(sim_low_rev, "ny_raise_act")["liveStatus"] == "Outside Large Developer Scope"


def test_api_policy_endpoints_and_refreshed_bundle():
    app = create_app(device_str="cpu")
    client = TestClient(app)

    r_high = client.post(
        "/api/policy/simulate",
        json={"training_flops_exp": 26.4, "annual_revenue_over_500m": True},
    )
    assert r_high.status_code == 200
    assert _find_regime(r_high.json(), "california_sb53")["liveStatus"] == "Large Frontier Developer Duties"

    r_low = client.post(
        "/api/policy/simulate",
        json={"training_flops_exp": 26.4, "annual_revenue_over_500m": False},
    )
    assert r_low.status_code == 200
    assert _find_regime(r_low.json(), "ny_raise_act")["liveStatus"] == "Outside Large Developer Scope"

    playbooks = build_advocacy_playbooks()
    assert len(playbooks) == 4
    assert all(pb["briefMarkdown"].strip() for pb in playbooks)

    root = Path(__file__).resolve().parents[1]
    bundle = json.loads((root / "web" / "data" / "run_bundle.json").read_text(encoding="utf-8"))
    assert len(bundle["dataPipeline"]["tokenizerPresets"]) == 3
    assert len(bundle["scalingPresets"]) == 4
    assert len(bundle["policy"]["advocacyPlaybooks"]) == 4
    expected_ckpts = {"base-full", "base-tdm-filtered", "sft", "dpo", "int8-quantized"}
    for preset_id, snaps in bundle["playgroundSnapshots"].items():
        assert set(snaps.keys()) == expected_ckpts, f"Missing checkpoint snapshot in {preset_id}"
