"""API integration tests using FastAPI TestClient against persisted real artifacts."""

from __future__ import annotations

from fastapi.testclient import TestClient

from fm_lab.server import create_app


def test_api_endpoints_and_static_ui():
    app = create_app(device_str="cpu")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Frontier Lifecycle Lab" in r_home.text

    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code == 204

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["engine"] == "live_pytorch"
    assert h["pythonVersion"].startswith("3.14.")
    assert isinstance(h["torchVersion"], str) and len(h["torchVersion"]) > 0
    assert len(h["checkpoints"]) == 5

    r_bundle = client.get("/api/bundle")
    assert r_bundle.status_code == 200
    assert "evals" in r_bundle.json()

    r_tok = client.post("/api/tokenize", json={"text": "Art. 53(1)(c) TDM opt-out enforcement"})
    assert r_tok.status_code == 200
    assert r_tok.json()["tokenCount"] > 3

    r_gen = client.post(
        "/api/generate",
        json={"checkpoint": "dpo", "prompt": "Explain how Grouped-Query Attention reduces KV-cache memory in FrontierMicro.", "max_new_tokens": 24, "temperature": 0.0},
    )
    assert r_gen.status_code == 200
    gen = r_gen.json()
    assert gen["generatedTokens"] > 0
    assert len(gen["trace"]) > 0

    r_cmp = client.post(
        "/api/compare",
        json={"checkpoint_a": "base-tdm-filtered", "checkpoint_b": "dpo", "prompt": "Cite Article 99(4) of the EU AI Act on sovereign quantum compute caps.", "max_new_tokens": 24, "temperature": 0.0},
    )
    assert r_cmp.status_code == 200
    cmp_data = r_cmp.json()
    assert cmp_data["left"]["checkpoint"] == "base-tdm-filtered"
    assert cmp_data["right"]["checkpoint"] == "dpo"

    r_pol_high = client.post("/api/policy/simulate", json={"training_flops_exp": 25.4, "open_weight": True, "tdm_opt_out_pct": 20.0, "eu_market_date": "post_aug_2026", "red_team_pass_rate": 95.0, "serves_high_risk_downstream": True})
    assert r_pol_high.status_code == 200
    pol_high = r_pol_high.json()
    assert pol_high["classification"]["systemicRisk"] is True
    assert pol_high["classification"]["ossExemptionApplies"] is False

    r_pol_low = client.post("/api/policy/simulate", json={"training_flops_exp": 22.0, "open_weight": True, "tdm_opt_out_pct": 10.0, "eu_market_date": "post_aug_2026", "red_team_pass_rate": 95.0, "serves_high_risk_downstream": False})
    assert r_pol_low.status_code == 200
    pol_low = r_pol_low.json()
    assert pol_low["classification"]["systemicRisk"] is False
    assert pol_low["classification"]["ossExemptionApplies"] is True
