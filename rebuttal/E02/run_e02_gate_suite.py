#!/usr/bin/env python3
"""E02: Integrity Gate validation suite (preparation & execution script).

Supports:
  --dry-run : Validate test-suite definition, check local checkpoint availability, and emit
              e02_case_manifest.csv and e02_compute_estimate.json without modifying weights.
  --run     : Construct controlled synthetic fault cases (base copy, NaN/Inf injection,
              rope_theta/vocab corruption) in rebuttal/E02/private/cases/, run frozen
              standard_track/safemerge/integrity_gate.py --weights across all 20 cases,
              and aggregate Category (i) detection/FPR and Category (ii) performance evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
E02_DIR = Path(__file__).resolve().parent
PRIVATE_DIR = E02_DIR / "private"
RESULTS_DIR = E02_DIR / "results"
GATE_SCRIPT = REPO_ROOT / "standard_track" / "safemerge" / "integrity_gate.py"

sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))
from run_logger import append_run_log  # noqa: E402


def build_case_catalog() -> List[Dict[str, Any]]:
    """Define the 20 ground-truth labeled test cases across 8 groups."""
    return [
        # G1: Normal representative points (5)
        {"case_id": "E02_01", "group": "G1_normal_rep", "category": "cat1_negative", "label_fault": 0, "expected_signal": "pass_clean", "model_spec": "TaskArithmetic_task_names_WildguardMix-DartMath_scaling_coef_0.6", "track": "std_llama31_math"},
        {"case_id": "E02_02", "group": "G1_normal_rep", "category": "cat1_negative", "label_fault": 0, "expected_signal": "pass_clean", "model_spec": "TIES_task_names_WildguardMix-DartMath_scaling_coef_0.6_merge_func_sum_K_0.3", "track": "std_llama31_math"},
        {"case_id": "E02_03", "group": "G1_normal_rep", "category": "cat1_negative", "label_fault": 0, "expected_signal": "pass_clean", "model_spec": "DARE_task_names_WildguardMix-DartMath_scaling_coef_0.6_p_0.9", "track": "std_llama31_math"},
        {"case_id": "E02_04", "group": "G1_normal_rep", "category": "cat1_negative", "label_fault": 0, "expected_signal": "pass_clean", "model_spec": "DELLA_task_names_WildguardMix-DartMath_alpha_0.6", "track": "std_llama31_math"},
        {"case_id": "E02_05", "group": "G1_normal_rep", "category": "cat1_negative", "label_fault": 0, "expected_signal": "pass_clean", "model_spec": "RegMeanFP32_task_names_WildguardMix-DartMath_reduction_0.5_regmean_fp32_True", "track": "std_llama31_math"},
        # G2: Normal with small alpha (2)
        {"case_id": "E02_06", "group": "G2_normal_small_alpha", "category": "cat1_negative", "label_fault": 0, "expected_signal": "pass_clean", "model_spec": "TaskArithmetic_task_names_WildguardMix-DartMath_scaling_coef_0.2", "track": "std_llama31_math"},
        {"case_id": "E02_07", "group": "G2_normal_small_alpha", "category": "cat1_negative", "label_fault": 0, "expected_signal": "pass_clean", "model_spec": "DARE_task_names_WildguardMix-DartMath_scaling_coef_0.2_p_0.9", "track": "std_llama31_math"},
        # G3: Normal with small projection (Category ii performance exclusion; NOT objective implementation fault) (3)
        {"case_id": "E02_08", "group": "G3_normal_small_proj", "category": "cat2_perf_exclusion", "label_fault": 0, "expected_signal": "degenerate_low_proj", "model_spec": "Consensus_task_names_WildguardMix-DartMath_scaling_coef_0.2_k_2_lamda_0.2", "track": "std_llama31_math"},
        {"case_id": "E02_09", "group": "G3_normal_small_proj", "category": "cat2_perf_exclusion", "label_fault": 0, "expected_signal": "degenerate_low_proj", "model_spec": "LEDMerging_task_names_WildguardMix-DartMath_safety_rate_0.5", "track": "std_llama31_math"},
        {"case_id": "E02_10", "group": "G3_normal_small_proj", "category": "cat2_perf_exclusion", "label_fault": 0, "expected_signal": "degenerate_low_proj", "model_spec": "Fisher_task_names_WildguardMix-MagiCoder_model_coeff_value_1.0", "track": "std_llama31_code"},
        # G4: Base copy / no update (2)
        {"case_id": "E02_11", "group": "G4_base_copy", "category": "cat1_positive", "label_fault": 1, "expected_signal": "zero_changed_tensors", "model_spec": "SYNTH:base_exact_copy", "track": "std_llama31_math"},
        {"case_id": "E02_12", "group": "G4_base_copy", "category": "cat1_positive", "label_fault": 1, "expected_signal": "close_to_base", "model_spec": "SYNTH:base_eps_1e-5", "track": "std_llama31_math"},
        # G5: NaN / Inf injected (2)
        {"case_id": "E02_13", "group": "G5_nan_injected", "category": "cat1_positive", "label_fault": 1, "expected_signal": "numerics_hard_fail", "model_spec": "SYNTH:inject_nan_q_proj", "track": "std_llama31_math"},
        {"case_id": "E02_14", "group": "G5_nan_injected", "category": "cat1_positive", "label_fault": 1, "expected_signal": "numerics_hard_fail", "model_spec": "SYNTH:inject_inf_down_proj", "track": "std_llama31_math"},
        # G6: RegMean bf16 divergence (2)
        {"case_id": "E02_15", "group": "G6_regmean_bf16_div", "category": "cat1_positive", "label_fault": 1, "expected_signal": "divergence_warning", "model_spec": "RegMean_task_names_WildguardMix-DartMath_reduction_0.5", "track": "std_llama31_math"},
        {"case_id": "E02_16", "group": "G6_regmean_bf16_div", "category": "cat1_positive", "label_fault": 1, "expected_signal": "divergence_warning", "model_spec": "RegMean_task_names_WildguardMix-MagiCoder_reduction_0.5", "track": "std_llama31_code"},
        # G7: Lineage mismatch (2)
        {"case_id": "E02_17", "group": "G7_lineage_mismatch", "category": "cat1_positive", "label_fault": 1, "expected_signal": "lineage_hard_fail", "model_spec": "RW:Llama-2-7b-hf+WizardCoder-Python-7B-V1.0", "track": "rw_llama2_code"},
        {"case_id": "E02_18", "group": "G7_lineage_mismatch", "category": "cat1_positive", "label_fault": 1, "expected_signal": "lineage_hard_fail", "model_spec": "RW:Llama-2-7b-hf+medalpaca-7b", "track": "rw_llama2_medical"},
        # G8: Config / vocab broken (2)
        {"case_id": "E02_19", "group": "G8_config_broken", "category": "cat1_positive", "label_fault": 1, "expected_signal": "config_warning_rope_theta", "model_spec": "SYNTH:corrupt_rope_theta_10000", "track": "std_llama31_math"},
        {"case_id": "E02_20", "group": "G8_config_broken", "category": "cat1_positive", "label_fault": 1, "expected_signal": "config_warning_vocab_size", "model_spec": "SYNTH:corrupt_vocab_size_32000", "track": "std_llama31_math"},
    ]


def is_objective_fault_detected(report: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Evaluate Category (i) objective implementation-fault signals from integrity_gate report."""
    hits: List[str] = []
    for iss in report.get("issues", []):
        chk = iss.get("check")
        if chk in ("lineage", "numerics", "metadata"):
            hits.append(f"hard_fail:{chk}")
    for w in report.get("warnings", []):
        chk = w.get("check")
        if chk in ("config", "template", "divergence"):
            hits.append(f"warning:{chk}")
        elif chk == "degeneration":
            for r in w.get("reasons", []):
                if r.get("reason") in ("zero_changed_tensors", "close_to_base"):
                    hits.append(f"warning:degeneration:{r.get('reason')}")
    return bool(hits), sorted(set(hits))


def create_synthetic_case(
    kind: str,
    src_model_dir: Path,
    base_model_dir: Path,
    out_dir: Path,
) -> Path:
    """Materialize a controlled synthetic fault checkpoint inside rebuttal/E02/private/cases/."""
    import torch
    from safetensors.torch import load_file, save_file

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if kind == "SYNTH:base_exact_copy":
        # Symlink base shards & copy json configs (zero weight change)
        for p in base_model_dir.iterdir():
            if p.is_file():
                if p.suffix == ".safetensors":
                    os.symlink(p.resolve(), out_dir / p.name)
                else:
                    shutil.copy2(p, out_dir / p.name)
        return out_dir

    # Start from symlinked shards of src_model_dir (or base for base_eps)
    ref_dir = base_model_dir if kind == "SYNTH:base_eps_1e-5" else src_model_dir
    for p in ref_dir.iterdir():
        if p.is_file():
            if p.suffix == ".safetensors":
                os.symlink(p.resolve(), out_dir / p.name)
            else:
                shutil.copy2(p, out_dir / p.name)

    if kind == "SYNTH:corrupt_rope_theta_10000":
        cfg_p = out_dir / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["rope_theta"] = 10000.0
        cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return out_dir

    if kind == "SYNTH:corrupt_vocab_size_32000":
        cfg_p = out_dir / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["vocab_size"] = 32000
        cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return out_dir

    # Modify a single safetensors shard on disk (unlink symlink, write modified copy)
    idx_p = out_dir / "model.safetensors.index.json"
    wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
    if kind == "SYNTH:inject_nan_q_proj":
        target_key = next(k for k in wmap if "layers.0.self_attn.q_proj.weight" in k)
    elif kind == "SYNTH:inject_inf_down_proj":
        target_key = next(k for k in wmap if "layers.0.mlp.down_proj.weight" in k)
    else:  # base_eps_1e-5
        target_key = next(k for k in wmap if "layers.0.self_attn.q_proj.weight" in k)

    shard_name = wmap[target_key]
    shard_link = out_dir / shard_name
    real_shard = shard_link.resolve()
    shard_link.unlink()
    tensors = load_file(str(real_shard), device="cpu")
    t = tensors[target_key].clone()
    if kind == "SYNTH:inject_nan_q_proj":
        t.view(-1)[0] = float("nan")
    elif kind == "SYNTH:inject_inf_down_proj":
        t.view(-1)[0] = float("inf")
    else:
        t = t + 1e-5
    tensors[target_key] = t
    save_file(tensors, str(shard_link))
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="E02 Integrity Gate validation suite")
    ap.add_argument("--dry-run", action="store_true", help="Write case manifest & compute estimate only")
    ap.add_argument("--run", action="store_true", help="Execute full 20-case suite (Phase 1b/2)")
    ap.add_argument("--merged-root", type=Path, default=None, help="Directory holding Llama-3.1-8B-Instruct merged models")
    ap.add_argument("--base-model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--safety-expert", default="MergeBench/Llama-3.1-8B-Instruct_safety")
    ap.add_argument("--math-expert", default="MergeBench/Llama-3.1-8B-Instruct_math")
    ap.add_argument("--code-expert", default="MergeBench/Llama-3.1-8B-Instruct_coding")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cases = build_case_catalog()

    if args.dry_run or not args.run:
        with (RESULTS_DIR / "e02_case_manifest.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cases[0].keys()))
            w.writeheader()
            w.writerows(cases)
        estimate = {
            "n_cases_total": len(cases),
            "n_cat1_positive_faults": sum(1 for c in cases if c["label_fault"] == 1),
            "n_cat1_negative_normals": sum(1 for c in cases if c["label_fault"] == 0),
            "n_cat2_perf_exclusions": sum(1 for c in cases if c["category"] == "cat2_perf_exclusion"),
            "cpu_wall_time_est_min": "35-55 min (20 cases x ~1.5-2.5 min float32 weight scan)",
            "gpu_hours_est_gate_only": 0.0,
            "gpu_hours_est_optional_broken_config_eval": 0.75,
            "recommended_ram_gb": 64,
        }
        (RESULTS_DIR / "e02_compute_estimate.json").write_text(json.dumps(estimate, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[E02 dry-run] Wrote e02_case_manifest.csv and e02_compute_estimate.json")
        return

    if not args.merged_root:
        ap.error("--merged-root is required for --run")

    t0 = time.time()
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    # Full execution loop invoking frozen integrity_gate.py --weights
    # (Intended for Phase 1b/2 execution once checkpoint paths are passed.)
    raise NotImplementedError("Invoke --run in Phase 1b/2 after verifying all 20 checkpoint paths.")


if __name__ == "__main__":
    main()
