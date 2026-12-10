"""Deterministic EU AI Act GPAI roadmap simulator and advocacy KPI framework."""

from __future__ import annotations

from typing import Any


LEGAL_CURRENCY_DATE = "10 December 2026"


def simulate_roadmap_policy(
    training_flops_exp: float = 25.2,
    open_weight: bool = False,
    tdm_opt_out_pct: float = 18.0,
    eu_market_date: str = "post_aug_2026",
    red_team_pass_rate: float = 92.0,
    serves_high_risk_downstream: bool = True,
    commission_designated_systemic: bool = False,
    measured_ablation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map model roadmap parameters to verified EU AI Act duties (currency: 10 December 2026)."""
    systemic_by_compute = training_flops_exp > 25.0
    systemic_risk = systemic_by_compute or commission_designated_systemic
    oss_exemption_applies = bool(open_weight and not systemic_risk)

    # Binding Level 1 obligations
    obligations: list[dict[str, Any]] = []
    obligations.append(
        {
            "id": "art53_1a_annex_xi",
            "citation": "Art. 53(1)(a) & Annex XI Reg. (EU) 2024/1689",
            "status": "exempt_oss" if oss_exemption_applies else ("required_section_2" if systemic_risk else "required_section_1"),
            "level": "Binding Level 1",
            "detail": (
                "Exempt under Art. 53(2) because weights are open-source and model has no systemic risk."
                if oss_exemption_applies
                else (
                    "Full Annex XI Sections 1 and 2 technical documentation (including red-team and mitigation logs) required for the AI Office."
                    if systemic_risk
                    else "Annex XI Section 1 technical documentation required for the AI Office and national authorities."
                )
            ),
        }
    )
    obligations.append(
        {
            "id": "art53_1b_annex_xii",
            "citation": "Art. 53(1)(b) & Annex XII Reg. (EU) 2024/1689",
            "status": "exempt_oss" if oss_exemption_applies else "required",
            "level": "Binding Level 1",
            "detail": (
                "Exempt under Art. 53(2) for non-systemic open-source releases."
                if oss_exemption_applies
                else "Must supply capabilities, limitations, context bounds, and data provenance info to downstream integrators."
            ),
        }
    )
    obligations.append(
        {
            "id": "art53_1c_tdm",
            "citation": "Art. 53(1)(c) Reg. (EU) 2024/1689 & Art. 4(3) Dir. (EU) 2019/790",
            "status": "required",
            "level": "Binding Level 1",
            "detail": (
                f"Mandatory for all GPAI models (including open-source): enforce machine-readable TDM reservations "
                f"(simulated opt-out rate {tdm_opt_out_pct:.1f}%)."
            ),
        }
    )
    obligations.append(
        {
            "id": "art53_1d_summary",
            "citation": "Art. 53(1)(d) Reg. (EU) 2024/1689",
            "status": "required",
            "level": "Binding Level 1",
            "detail": "Mandatory public summary of training content on the Commission / AI Office template (Sections 1 to 3), even for open-source GPAI.",
        }
    )
    obligations.append(
        {
            "id": "art55_systemic",
            "citation": "Art. 51(2) & Art. 55 Reg. (EU) 2024/1689",
            "status": "required" if systemic_risk else "not_triggered",
            "level": "Binding Level 1",
            "detail": (
                "Triggered by >10^25 FLOPs presumption or Commission designation: standardized evals, adversarial red-teaming, "
                "risk mitigation, serious incident reporting, and cybersecurity protections."
                if systemic_risk
                else "Not triggered below 10^25 FLOPs unless designated by the Commission under Annex XIII criteria."
            ),
        }
    )

    # Non-binding guidance & voluntary pathways (strictly separated from Level 1)
    guidance_flags: list[dict[str, Any]] = [
        {
            "id": "comm_1e23_guideline",
            "instrument": "European Commission GPAI Scope Guidelines",
            "level": "Non-Binding Guidance",
            "active": training_flops_exp >= 23.0,
            "detail": (
                f"10^{training_flops_exp:.1f} FLOPs meets or exceeds the Commission's non-binding 10^23 FLOPs indicative GPAI training compute threshold."
                if training_flops_exp >= 23.0
                else f"10^{training_flops_exp:.1f} FLOPs sits below the Commission's non-binding 10^23 FLOPs indicative GPAI threshold."
            ),
        },
        {
            "id": "art56_cop",
            "instrument": "Art. 56 GPAI Code of Practice (amended Art. 56(6) via Reg. (EU) 2026/1744)",
            "level": "Voluntary Instrument",
            "active": True,
            "detail": (
                "Voluntary adherence provides a structured presumption of conformity pathway monitored for adequacy by the Commission and AI Board; "
                "its Safety and Security Chapter targets systemic-risk models."
            ),
        },
    ]

    # Timeline & enforcement state as of 10 December 2026
    if eu_market_date == "pre_aug_2025":
        timeline = {
            "status": "Transitional window (Art. 111(3))",
            "deadline": "2 August 2027",
            "enforcementActive": False,
            "summary": (
                "Models placed on the EU market before 2 August 2025 benefit from the Art. 111(3) transition until 2 August 2027. "
                "Note: material retraining or new model placement after 2 August 2025 forfeits grandfathering."
            ),
        }
    else:
        timeline = {
            "status": "Binding & Commission enforcement active",
            "deadline": "2 August 2025 (duties) / 2 August 2026 (Art. 101 fines operational)",
            "enforcementActive": True,
            "summary": (
                "Chapter V GPAI obligations have applied since 2 August 2025, and Commission enforcement including Art. 101 fines "
                "(up to 3% annual worldwide turnover or EUR 15,000,000) has been operational since 2 August 2026."
            ),
        }

    omnibus_note = (
        "Regulation (EU) 2026/1744 (in force 27 July 2026) left Articles 53 and 55 unchanged. "
        + (
            "Downstream high-risk integrators you serve now have deferred compliance deadlines: 2 December 2027 (Annex III standalone) "
            "and 2 August 2028 (Annex I embedded), creating lead time to harmonize Annex XII documentation."
            if serves_high_risk_downstream
            else "Downstream Annex III/I deferrals do not extend GPAI Chapter V timelines."
        )
    )

    # Launch gate evaluation + illustrative small-scale capability sensitivity
    gate_blockers: list[str] = []
    if systemic_risk and red_team_pass_rate < 90.0:
        gate_blockers.append(
            f"Red-team pass rate ({red_team_pass_rate:.0f}%) below 90% internal systemic-risk threshold under Art. 55."
        )
    if oss_exemption_applies is False and not systemic_risk:
        gate_actions = [
            "Complete Annex XI Section 1 technical documentation and Annex XII downstream integration packet.",
            "Enforce Art. 4(3) TDM opt-out filter and publish the Commission Art. 53(1)(d) summary.",
        ]
    elif systemic_risk:
        gate_actions = [
            "Execute Art. 55 adversarial red-teaming, serious incident monitoring protocol, and cybersecurity hardening.",
            "Compile Annex XI Sections 1 and 2 + Annex XII + Art. 53(1)(d) public summary prior to EU placement.",
            "Assess voluntary Art. 56 Code of Practice Safety & Security Chapter alignment.",
        ]
    else:
        gate_actions = [
            "Maintain Art. 53(1)(c) TDM opt-out pipeline and publish the Art. 53(1)(d) public summary.",
            "Document open-source license eligibility to rely on Art. 53(2) Annex XI/XII exemption.",
        ]

    # Illustrative capability projection anchored explicitly to FrontierMicro ablation ratio
    base_retained = 14.0
    if measured_ablation and measured_ablation.get("baseFilteredRetainedPpl"):
        base_retained = float(measured_ablation["baseFilteredRetainedPpl"])
    projected_retained_ppl = round(base_retained * (1.0 + 0.0025 * (tdm_opt_out_pct - 18.0)), 2)

    return {
        "legalCurrencyDate": LEGAL_CURRENCY_DATE,
        "inputs": {
            "trainingFlopsExp": training_flops_exp,
            "trainingFlopsDisplay": f"10^{training_flops_exp:.1f} FLOPs",
            "openWeight": open_weight,
            "tdmOptOutPct": tdm_opt_out_pct,
            "euMarketDate": eu_market_date,
            "redTeamPassRate": red_team_pass_rate,
            "servesHighRiskDownstream": serves_high_risk_downstream,
            "commissionDesignatedSystemic": commission_designated_systemic,
        },
        "classification": {
            "systemicRisk": systemic_risk,
            "systemicReason": (
                "Art. 51(2) > 10^25 FLOPs presumption"
                if systemic_by_compute
                else ("Commission designation" if commission_designated_systemic else "Standard GPAI tier (below 10^25 FLOPs)")
            ),
            "ossExemptionApplies": oss_exemption_applies,
            "art101FineCeiling": "Up to 3% annual worldwide turnover or EUR 15,000,000, whichever is higher",
        },
        "obligations": obligations,
        "guidanceFlags": guidance_flags,
        "timeline": timeline,
        "omnibusNote": omnibus_note,
        "gateStatus": "BLOCKED" if gate_blockers else "READY_FOR_HUMAN_SIGNOFF",
        "gateBlockers": gate_blockers,
        "recommendedActions": gate_actions,
        "illustrativeProjection": {
            "projectedRetainedPpl": projected_retained_ppl,
            "disclaimer": "Illustrative sensitivity extrapolated from FrontierMicro Stage 1 TDM ablation; does not predict frontier-scale capability.",
        },
    }


def build_advocacy_kpi_framework(bundle_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Define measurable DeepMind technical-engagement advocacy workstreams and KPIs."""
    workstreams = [
        {
            "id": "ws_tdm_standards",
            "title": "Machine-Readable TDM Standard Harmonization",
            "regulation": "Art. 53(1)(c) AI Act & Art. 4(3) Dir. (EU) 2019/790",
            "roadmapRisk": "Ambiguous crawl opt-out syntax risks forced post-hoc model retraining or over-filtering.",
            "technicalAsset": "Stage 0 TDM gate + Stage 1 dual-base ablation quantifying retained vs opted-out PPL.",
            "kpis": [
                {"metric": "Retained domain perplexity drift", "baseline": "Uncalibrated scrape", "target": "< 2% drift vs baseline", "measuredInLab": True},
                {"metric": "Opt-out enforcement precision", "baseline": "Manual domain blocklist", "target": "100% tagged opt-outs excluded", "measuredInLab": True},
                {"metric": "Retraining cycle avoidance", "baseline": "14-day rollback risk", "target": "0 mid-run restarts", "measuredInLab": False},
            ],
        },
        {
            "id": "ws_redteam_harmonization",
            "title": "Art. 55 Adversarial Evaluation & Code Alignment",
            "regulation": "Art. 55 & Art. 56(6) Reg. (EU) 2024/1689 (amended by Reg. (EU) 2026/1744)",
            "roadmapRisk": "Fragmented national red-team protocols multiply bespoke eval runs before EU launch.",
            "technicalAsset": "Stage 2 DPO alignment + Stage 3 Carlini canary probes + 12-case red-team suite.",
            "kpis": [
                {"metric": "Adversarial refusal pass rate", "baseline": "Pre-DPO SFT baseline", "target": ">= 90% pass across 4 attack classes", "measuredInLab": True},
                {"metric": "Carlini canary exposure (k=30)", "baseline": "Raw un-scrubbed pretraining", "target": "<= 1.5 bits (near chance)", "measuredInLab": True},
                {"metric": "Duplicate compliance eval overhead", "baseline": "Per-regulator custom harnesses", "target": "1 unified Annex XI Sec. 2 packet", "measuredInLab": False},
            ],
        },
        {
            "id": "ws_annex_xi_automation",
            "title": "Trade-Secret-Safe Annex XI / Art. 53(1)(d) Telemetry",
            "regulation": "Art. 53(1)(a), (d) & Commission Template",
            "roadmapRisk": "Manual documentation delays launch windows and risks disclosing proprietary mixtures.",
            "technicalAsset": "Automated `reports.py` generator binding SHA-256 checkpoints and funnel metrics.",
            "kpis": [
                {"metric": "Documentation lag after final checkpoint", "baseline": "3-6 weeks manual drafting", "target": "Same-day build artifact export", "measuredInLab": True},
                {"metric": "Artifact-to-checkpoint hash parity", "baseline": "Static spreadsheets", "target": "100% SHA-256 verified", "measuredInLab": True},
            ],
        },
        {
            "id": "ws_quant_deployment_parity",
            "title": "Post-Quantization Safety Parity for Serving Roadmaps",
            "regulation": "Art. 55 & Downstream Integration (Annex XII)",
            "roadmapRisk": "Aggressive INT8/INT4 serving compression silently degrades safety refusals in production.",
            "technicalAsset": "Stage 4 INT8 per-channel quantizer + GQA 3:1 KV-cache sizing + parity test gate.",
            "kpis": [
                {"metric": "Linear weight memory reduction", "baseline": "FP32 reference", "target": ">= 3.8x compression", "measuredInLab": True},
                {"metric": "Post-quantization red-team retention", "baseline": "Unverified deployment", "target": "0 regression vs DPO FP32", "measuredInLab": True},
            ],
        },
    ]
    return {
        "frameworkTitle": "Technical Engagement Roadmap Impact KPIs",
        "currencyDate": LEGAL_CURRENCY_DATE,
        "workstreams": workstreams,
        "note": "Metrics flagged `measuredInLab: true` are directly observed in `run_bundle.json`; operational cycle estimates illustrate team workflow targets.",
    }
