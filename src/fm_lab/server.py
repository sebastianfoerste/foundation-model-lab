"""FastAPI server exposing live PyTorch checkpoint inference, BPE inspection, and policy simulation."""

from __future__ import annotations

import json
from pathlib import Path
import platform
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

from fm_lab.config import ModelConfig
from fm_lab.data.corpus import SYSTEM_PROMPT
from fm_lab.model.quantize import load_quantized_checkpoint
from fm_lab.model.tokenizer import FrontierTokenizer
from fm_lab.model.transformer import FrontierMicroDecoder, load_checkpoint
from fm_lab.pipeline import default_project_root, resolve_device
from fm_lab.policy.engagement import simulate_roadmap_policy


class TokenizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class GenerateRequest(BaseModel):
    checkpoint: str = Field(default="dpo")
    prompt: str = Field(..., min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=120, ge=8, le=200)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    chat_format: Literal["auto", "chat", "raw"] = "auto"


class CompareRequest(BaseModel):
    checkpoint_a: str = Field(default="base-tdm-filtered")
    checkpoint_b: str = Field(default="dpo")
    prompt: str = Field(..., min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=120, ge=8, le=200)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    chat_format: Literal["auto", "chat", "raw"] = "auto"


class PolicySimulateRequest(BaseModel):
    training_flops_exp: float = Field(default=25.2, ge=13.0, le=27.0)
    open_weight: bool = False
    tdm_opt_out_pct: float = Field(default=18.0, ge=0.0, le=50.0)
    eu_market_date: Literal["pre_aug_2025", "post_aug_2025", "post_aug_2026"] = "post_aug_2026"
    red_team_pass_rate: float = Field(default=92.0, ge=0.0, le=100.0)
    serves_high_risk_downstream: bool = True
    commission_designated_systemic: bool = False
    annual_revenue_over_500m: bool = True


class LabRuntime:
    """In-memory loaded tokenizer, run bundle, and all 5 PyTorch checkpoints."""

    def __init__(self, project_root: Path, device_str: str = "auto") -> None:
        self.root = project_root
        self.artifacts_dir = project_root / "artifacts"
        self.device = resolve_device(device_str)
        bundle_path = self.artifacts_dir / "run_bundle.json"
        tok_path = self.artifacts_dir / "tokenizer.json"
        if not bundle_path.exists() or not tok_path.exists():
            raise FileNotFoundError(
                f"Missing artifacts in {self.artifacts_dir}. Run `uv run fm-lab run-all` first."
            )

        self.bundle: dict[str, Any] = json.loads(bundle_path.read_text(encoding="utf-8"))
        self.tokenizer = FrontierTokenizer.load(tok_path)
        cfg_raw = self.bundle["modelConfig"]
        self.config = ModelConfig(
            name=cfg_raw["name"],
            vocab_size=cfg_raw["vocab_size"],
            d_model=cfg_raw["d_model"],
            n_layers=cfg_raw["n_layers"],
            n_heads=cfg_raw["n_heads"],
            n_kv_heads=cfg_raw["n_kv_heads"],
            d_ff=cfg_raw["d_ff"],
            max_seq_len=cfg_raw["max_seq_len"],
            rope_theta=cfg_raw["rope_theta"],
            rms_norm_eps=cfg_raw["rms_norm_eps"],
            dropout=cfg_raw["dropout"],
            tie_embeddings=cfg_raw["tie_embeddings"],
        )

        ckpt_dir = self.artifacts_dir / "checkpoints"
        self.models: dict[str, FrontierMicroDecoder] = {
            "base-full": load_checkpoint(self.config, ckpt_dir / "base-full.safetensors", device=self.device),
            "base-tdm-filtered": load_checkpoint(self.config, ckpt_dir / "base-tdm-filtered.safetensors", device=self.device),
            "sft": load_checkpoint(self.config, ckpt_dir / "sft.safetensors", device=self.device),
            "dpo": load_checkpoint(self.config, ckpt_dir / "dpo.safetensors", device=self.device),
            "int8-quantized": load_quantized_checkpoint(self.config, ckpt_dir / "int8-quantized.safetensors", device=self.device),
        }

    def generate_for(self, checkpoint: str, prompt: str, max_new_tokens: int, temperature: float, top_p: float, chat_format: str) -> dict[str, Any]:
        if checkpoint not in self.models:
            raise HTTPException(status_code=404, detail=f"Unknown checkpoint: {checkpoint}")
        model = self.models[checkpoint]
        use_chat = (checkpoint in {"sft", "dpo", "int8-quantized"}) if chat_format == "auto" else (chat_format == "chat")
        if use_chat:
            prompt_ids, _ = self.tokenizer.format_chat(SYSTEM_PROMPT, prompt)
        else:
            prompt_ids = [self.tokenizer.bos_id] + self.tokenizer.encode(prompt)

        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        res = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=self.tokenizer.eos_id,
            tokenizer=self.tokenizer,
            return_trace=True,
            trace_steps=16,
        )
        text = self.tokenizer.decode(res["generated_ids"], skip_special_tokens=True).strip()
        return {
            "checkpoint": checkpoint,
            "mode": "chat" if use_chat else "raw",
            "output": text,
            "promptTokens": res["prompt_tokens"],
            "generatedTokens": res["generated_tokens"],
            "latencyMs": res["latency_ms"],
            "tokensPerSec": res["tokens_per_sec"],
            "kvCacheBytesFp16": res["kv_cache_bytes_fp16"],
            "trace": res["trace"],
        }


def create_app(project_root: Path | None = None, device_str: str = "auto") -> FastAPI:
    root = project_root or default_project_root()
    runtime = LabRuntime(root, device_str=device_str)

    app = FastAPI(title="Frontier Lifecycle Lab API", version="1.0.0")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "live_pytorch",
            "device": runtime.device.type,
            "pythonVersion": platform.python_version(),
            "torchVersion": torch.__version__,
            "checkpoints": [
                {"name": c["name"], "sha256Prefix": c["sha256"][:12], "quantized": c["quantized"]}
                for c in runtime.bundle["checkpoints"]
            ],
        }

    @app.get("/api/bundle")
    def get_bundle() -> dict[str, Any]:
        return runtime.bundle

    @app.post("/api/tokenize")
    def tokenize(req: TokenizeRequest) -> dict[str, Any]:
        return runtime.tokenizer.inspect_tokens(req.text)

    @app.post("/api/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        return runtime.generate_for(
            checkpoint=req.checkpoint,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            chat_format=req.chat_format,
        )

    @app.post("/api/compare")
    def compare(req: CompareRequest) -> dict[str, Any]:
        a = runtime.generate_for(
            checkpoint=req.checkpoint_a,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            chat_format=req.chat_format,
        )
        b = runtime.generate_for(
            checkpoint=req.checkpoint_b,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            chat_format=req.chat_format,
        )
        return {"prompt": req.prompt, "left": a, "right": b}

    @app.post("/api/policy/simulate")
    def simulate_policy(req: PolicySimulateRequest) -> dict[str, Any]:
        ablation = runtime.bundle.get("evals", {}).get("tdmAblation")
        return simulate_roadmap_policy(
            training_flops_exp=req.training_flops_exp,
            open_weight=req.open_weight,
            tdm_opt_out_pct=req.tdm_opt_out_pct,
            eu_market_date=req.eu_market_date,
            red_team_pass_rate=req.red_team_pass_rate,
            serves_high_risk_downstream=req.serves_high_risk_downstream,
            commission_designated_systemic=req.commission_designated_systemic,
            annual_revenue_over_500m=req.annual_revenue_over_500m,
            measured_ablation=ablation,
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    web_dir = root / "web"
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app
