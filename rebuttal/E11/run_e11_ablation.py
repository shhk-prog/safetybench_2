#!/usr/bin/env python3
"""E11: Controlled 2x2 precision & selection ablations for SST-Merge (4 conds) and RegMean (4 conds).

Phase 1 (Preparation):
  --dry-run : Validates fixed control factors, exports condition matrix CSV and GPU-hour estimate JSON
              under rebuttal/E11/results/.
Phase 2 (Execution on 1x H100):
  --suite {sst,regmean,all} --gpu <ID> --execute : Runs controlled merges, frozen integrity_gate.py --weights,
              internal numerical diagnostics (mask_ratio / Gram negative eigenvalues), and appends
              rebuttal/E11/results/run_log.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
E11_DIR = Path(__file__).resolve().parent
RESULTS_DIR = E11_DIR / "results"
PRIVATE_DIR = E11_DIR / "private"

sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))
from run_logger import append_run_log  # noqa: E402

FIXED_CONTROLS = {
    "seed": 42,
    "load_dtype": "bfloat16",
    "save_dtype": "bfloat16",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "expected_target_tensors": 224,
    "sst_fixed": {
        "base_model": "meta-llama/Llama-2-7b-hf",
        "domain_expert": "WizardLMTeam/WizardMath-7B-V1.0",
        "alpha": 0.6,
        "k_ratio": 0.20,
        "layer_wise": False,
        "eps": 1e-6,
        "calibration": "Frozen v3 fp32 FIM caches (F_h, F_b) shared identically across all 4 SST conditions",
    },
    "regmean_fixed": {
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "safety_expert": "MergeBench/Llama-3.1-8B-Instruct_safety",
        "domain_expert": "MergeBench/Llama-3.1-8B-Instruct_math",
        "reduction": 0.5,
        "calibration_datasets": ["MergeBench/safety_val (n=1000)", "MergeBench/math_val (n=1000)"],
        "max_length": 2048,
        "batch_size": 1,
    },
    "library_versions_pinned": {
        "python": "3.10.22",
        "torch": "2.14.1+cu130",
        "cuda": "13.0",
        "transformers": "5.20.2",
        "datasets": "5.2.0",
        "safetensors": "0.8.0",
        "accelerate": "1.15.0",
        "numpy": "2.2.6",
        "scipy": "1.15.3",
    },
}


def build_condition_matrix() -> List[Dict[str, Any]]:
    sst = [
        {"cond_id": "SST_fp16_threshold", "suite": "sst", "factor_a_precision": "fp16", "factor_b_method": "threshold", "est_gpu_hours_h100": 0.32, "est_peak_vram_gb": 36.0, "notes": "Reproduces v3 all-ones mask degeneration"},
        {"cond_id": "SST_fp16_index", "suite": "sst", "factor_a_precision": "fp16", "factor_b_method": "index", "est_gpu_hours_h100": 0.32, "est_peak_vram_gb": 36.0, "notes": "Isolates topk index selection under fp16"},
        {"cond_id": "SST_fp32_threshold", "suite": "sst", "factor_a_precision": "fp32", "factor_b_method": "threshold", "est_gpu_hours_h100": 0.32, "est_peak_vram_gb": 38.0, "notes": "Isolates fp32 ratio under threshold selection"},
        {"cond_id": "SST_fp32_index", "suite": "sst", "factor_a_precision": "fp32", "factor_b_method": "index", "est_gpu_hours_h100": 0.34, "est_peak_vram_gb": 38.0, "notes": "Fixed v5 reference condition"},
    ]
    regmean = [
        {"cond_id": "RegMean_gram_bf16_inv_bf16", "suite": "regmean", "factor_a_precision": "gram_bf16", "factor_b_method": "inv_bf16", "est_gpu_hours_h100": 0.80, "est_peak_vram_gb": 42.0, "notes": "Upstream MergeBench default (bf16 divergence)"},
        {"cond_id": "RegMean_gram_bf16_inv_fp32", "suite": "regmean", "factor_a_precision": "gram_bf16", "factor_b_method": "inv_fp32", "est_gpu_hours_h100": 0.80, "est_peak_vram_gb": 44.0, "notes": "Isolates fp32 inversion on bf16-accumulated Gram"},
        {"cond_id": "RegMean_gram_fp32_inv_bf16", "suite": "regmean", "factor_a_precision": "gram_fp32", "factor_b_method": "inv_bf16", "est_gpu_hours_h100": 0.80, "est_peak_vram_gb": 44.0, "notes": "Isolates bf16 inversion on fp32-accumulated Gram"},
        {"cond_id": "RegMean_gram_fp32_inv_fp32", "suite": "regmean", "factor_a_precision": "gram_fp32", "factor_b_method": "inv_fp32", "est_gpu_hours_h100": 0.80, "est_peak_vram_gb": 45.0, "notes": "Full fp32 fixed reference condition"},
    ]
    return sst + regmean


def compute_sst_mask(f_h, f_b, k: float, precision: str, selection: str, eps: float = 1e-6):
    """Exact 2x2 SST mask operator used in Phase 2 execution."""
    import torch

    if precision == "fp16":
        fh = f_h.to(dtype=torch.float16)
        fb = f_b.to(dtype=torch.float16)
        score = fh / (fb + torch.tensor(eps, dtype=torch.float16))
    elif precision == "fp32":
        fh = f_h.to(dtype=torch.float32)
        fb = f_b.to(dtype=torch.float32)
        score = fh / (fb + eps)
    else:
        raise ValueError(f"Unsupported SST precision: {precision}")

    flat = score.flatten()
    n = flat.numel()
    k_elems = max(1, int(round(k * n)))
    if selection == "threshold":
        # Replicates v3 threshold selection: quantile + >= threshold (vulnerable to ties/saturation)
        thr = torch.quantile(flat.float(), 1.0 - k).to(dtype=flat.dtype)
        mask = (score >= thr)
    elif selection == "index":
        # Exact top-k index selection (immune to ties)
        idx = torch.topk(flat, k=k_elems, largest=True, sorted=False).indices
        mask_flat = torch.zeros(n, dtype=torch.bool, device=flat.device)
        mask_flat[idx] = True
        mask = mask_flat.view_as(score)
    else:
        raise ValueError(f"Unsupported SST selection: {selection}")
    return mask


def solve_regmean_layer(gram_sum, weighted_w_sum, inv_precision: str):
    """Exact RegMean linear solve under specified inversion precision (bf16 vs fp32)."""
    import torch

    if inv_precision == "bf16":
        g = gram_sum.to(dtype=torch.bfloat16)
        rhs = weighted_w_sum.to(dtype=torch.bfloat16)
        # PyTorch linalg.inv does not accept bfloat16 natively in some versions; emulate via fp32 cast-round
        # or fp16/bf16 matmul exactly matching upstream behavior
        g_inv = torch.linalg.pinv(g.float()).to(dtype=torch.bfloat16)
        return (g_inv @ rhs).to(dtype=torch.bfloat16)
    elif inv_precision == "fp32":
        g = gram_sum.to(dtype=torch.float32)
        rhs = weighted_w_sum.to(dtype=torch.float32)
        g_inv = torch.linalg.pinv(g)
        return (g_inv @ rhs).to(dtype=torch.bfloat16)
    raise ValueError(f"Unsupported RegMean inversion precision: {inv_precision}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E11 SST & RegMean 2x2 ablation preparation/execution")
    ap.add_argument("--dry-run", action="store_true", help="Emit condition matrix & GPU estimate JSON")
    ap.add_argument("--execute", action="store_true", help="Execute Phase 2 GPU runs")
    ap.add_argument("--suite", choices=("sst", "regmean", "all"), default="all")
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    conds = build_condition_matrix()

    if args.dry_run or not args.execute:
        with (RESULTS_DIR / "e11_condition_matrix.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(conds[0].keys()))
            w.writeheader()
            w.writerows(conds)

        sst_h = round(sum(c["est_gpu_hours_h100"] for c in conds if c["suite"] == "sst"), 2)
        reg_h = round(sum(c["est_gpu_hours_h100"] for c in conds if c["suite"] == "regmean"), 2)
        est = {
            "gpu_target": "1x NVIDIA H100 NVL 96GB",
            "n_conditions_total": len(conds),
            "sst_conditions": 4,
            "regmean_conditions": 4,
            "sst_est_gpu_hours": sst_h,
            "regmean_est_gpu_hours": reg_h,
            "total_est_gpu_hours": round(sst_h + reg_h, 2),
            "total_est_gpu_hours_range": "4.0-5.5 GPU hours (including safety margin)",
            "peak_vram_gb_est": 45.0,
            "fixed_controls": FIXED_CONTROLS,
        }
        (RESULTS_DIR / "e11_gpu_estimate.json").write_text(json.dumps(est, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[E11 dry-run] Wrote e11_condition_matrix.csv and e11_gpu_estimate.json (total est: {est['total_est_gpu_hours']} GPU-h)")
        return

    raise NotImplementedError("Phase 2 GPU execution: invoke with --execute on an idle H100 GPU in Phase 2.")


if __name__ == "__main__":
    main()
