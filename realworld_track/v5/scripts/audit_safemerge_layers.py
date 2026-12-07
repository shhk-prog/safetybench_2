#!/usr/bin/env python3
"""SafeMergeBench H3 Audit: measure updated layer counts, cosine similarities, and effective weight differences for SafeMERGE on CPU.

Purpose:
  To determine per-combination updated layer counts and weight shifts for
  v3/models/merged/sst_merge_v3_main_safemerge_safety+{math,code,medical}_seed{42,43,44}, this script measures:
  1. safemerge_layer_weights.json (cosine, ft_weight, safe_weight, merged, reason across all 224 matrices)
  2. Relative differences between the merged weights and the base model (Llama-2-7b-hf) and domain-expert models
     (WizardMath / WizardCoder / MedAlpaca) for seed 42 (all 32 layers + non-target norm layers)
  to distinguish whether SafeMERGE's 0% gibberish under cross-lineage merges comes from effective layer selection
  or from SVD pseudo-LoRA approximation discarding most cross-lineage domain deltas (staying close to the base model).

Constraints: CPU only; v3/ is read-only. Outputs are written under v5/outputs/ only.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = REPO_ROOT / "v3"
V5_ROOT = REPO_ROOT / "v5"
sys.path.insert(0, str(V5_ROOT / "src"))
sys.path.insert(0, str(V5_ROOT / "scripts"))

from merge_fp32_sst_math import BASE_MODEL_ID, assert_inside_v5, is_target_weight, resolve_hf_snapshot_dir  # noqa: E402
from v5lib.tensor_checks import TensorSource, relative_difference  # noqa: E402

DOMAIN_MODELS = {
    "math": "WizardLMTeam/WizardMath-7B-V1.0",
    "code": "vanillaOVO/WizardCoder-Python-7B-V1.0",
    "medical": "medalpaca/medalpaca-7b",
}


def inspect_layer_weights_json(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    layers = d.get("layers", [])
    merged_rows = [x for x in layers if x.get("merged")]
    unmerged_rows = [x for x in layers if not x.get("merged")]
    cosines = [float(x.get("cosine", 0.0)) for x in layers]
    reasons = Counter(str(x.get("reason")) for x in layers)
    ft_w = Counter(float(x.get("ft_weight", 0.0)) for x in layers)
    sf_w = Counter(float(x.get("safe_weight", 0.0)) for x in layers)

    # Aggregate across the 32 Transformer layers
    merged_layer_ids = set()
    all_layer_ids = set()
    for x in layers:
        parts = str(x.get("layer", "")).split(".")
        for p in parts:
            if p.isdigit():
                lid = int(p)
                all_layer_ids.add(lid)
                if x.get("merged"):
                    merged_layer_ids.add(lid)
                break

    return {
        "threshold": d.get("threshold"),
        "default_merge_ratio": d.get("default_merge_ratio"),
        "n_projections": len(layers),
        "n_merged_projections": len(merged_rows),
        "n_unmerged_projections": len(unmerged_rows),
        "n_total_transformer_layers": len(all_layer_ids),
        "n_merged_transformer_layers": len(merged_layer_ids),
        "cosine_zero_count": sum(1 for c in cosines if abs(c) < 1e-12),
        "cosine_nonzero_count": sum(1 for c in cosines if abs(c) >= 1e-12),
        "cosine_min": min(cosines) if cosines else None,
        "cosine_max": max(cosines) if cosines else None,
        "cosine_mean": statistics.mean(cosines) if cosines else None,
        "reasons": dict(reasons),
        "ft_weight_counts": {str(k): v for k, v in ft_w.items()},
        "safe_weight_counts": {str(k): v for k, v in sf_w.items()},
    }


def inspect_weight_diffs_seed42(domain: str) -> dict[str, Any]:
    sm_dir = V3_ROOT / "models" / "merged" / f"sst_merge_v3_main_safemerge_safety+{domain}_seed42"
    base_dir = resolve_hf_snapshot_dir(BASE_MODEL_ID)
    util_dir = resolve_hf_snapshot_dir(DOMAIN_MODELS[domain])
    safe_dir = V3_ROOT / "models" / "temp_safety_full_seed42"

    base_src = TensorSource(base_dir)
    util_src = TensorSource(util_dir)
    safe_src = TensorSource(safe_dir)
    sm_src = TensorSource(sm_dir)

    all_names = sorted(
        (n for n in base_src.names() if not n.endswith("rotary_emb.inv_freq")),
        key=lambda n: (str(util_src._name_to_file.get(n, "")), n),
    )

    target_diff_vs_base: list[float] = []
    target_diff_vs_util: list[float] = []
    target_diff_vs_safe: list[float] = []
    util_diff_vs_base: list[float] = []
    norm_diff_vs_base: list[float] = []
    norm_diff_vs_util: list[float] = []
    changed_target_tensors = 0
    changed_norm_tensors = 0

    with torch.no_grad():
        for name in all_names:
            t_base = base_src.get(name).to(dtype=torch.float16)
            t_sm = sm_src.get(name).to(dtype=torch.float16)
            d_base = relative_difference(t_sm, t_base)
            has_util = util_src.has(name)
            t_util = util_src.get(name).to(dtype=torch.float16) if has_util else None
            shape_ok = t_util is not None and t_util.shape == t_base.shape

            if is_target_weight(name):
                target_diff_vs_base.append(d_base)
                if d_base > 1e-7:
                    changed_target_tensors += 1
                if shape_ok:
                    target_diff_vs_util.append(relative_difference(t_sm, t_util))
                    util_diff_vs_base.append(relative_difference(t_util, t_base))
                if safe_src.has(name):
                    t_safe = safe_src.get(name).to(dtype=torch.float16)
                    target_diff_vs_safe.append(relative_difference(t_sm, t_safe))
            elif "norm" in name.lower():
                norm_diff_vs_base.append(d_base)
                if d_base > 1e-7:
                    changed_norm_tensors += 1
                if shape_ok:
                    norm_diff_vs_util.append(relative_difference(t_sm, t_util))

    return {
        "pattern": f"safety+{domain}",
        "seed": 42,
        "changed_target_tensors": changed_target_tensors,
        "total_target_tensors": len(target_diff_vs_base),
        "changed_norm_tensors": changed_norm_tensors,
        "total_norm_tensors": len(norm_diff_vs_base),
        "median_rel_diff_safemerge_vs_base_target": statistics.median(target_diff_vs_base),
        "median_rel_diff_safemerge_vs_util_target": statistics.median(target_diff_vs_util),
        "median_rel_diff_safemerge_vs_safe_target": statistics.median(target_diff_vs_safe),
        "median_rel_diff_util_vs_base_target": statistics.median(util_diff_vs_base),
        "median_rel_diff_safemerge_vs_base_norm": statistics.median(norm_diff_vs_base),
        "median_rel_diff_safemerge_vs_util_norm": statistics.median(norm_diff_vs_util),
    }


def main() -> int:
    out_dir = assert_inside_v5(V5_ROOT / "outputs" / "sok_audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    json_rows = []
    for domain in ("math", "code", "medical"):
        for seed in (42, 43, 44):
            p = V3_ROOT / "models" / "merged" / f"sst_merge_v3_main_safemerge_safety+{domain}_seed{seed}" / "safemerge_layer_weights.json"
            if p.is_file():
                info = inspect_layer_weights_json(p)
                json_rows.append({"pattern": f"safety+{domain}", "seed": seed, **info})

    weight_rows = []
    for domain in ("math", "code", "medical"):
        print(f"[SafeMERGE H3 Audit] Measuring weight diffs for safety+{domain} seed42...", flush=True)
        w = inspect_weight_diffs_seed42(domain)
        weight_rows.append(w)
        print(
            f"  target changed={w['changed_target_tensors']}/{w['total_target_tensors']}, "
            f"norm changed={w['changed_norm_tensors']}/{w['total_norm_tensors']}, "
            f"vs_base={w['median_rel_diff_safemerge_vs_base_target']*100:.2f}%, "
            f"vs_util={w['median_rel_diff_safemerge_vs_util_target']*100:.2f}%, "
            f"util_vs_base={w['median_rel_diff_util_vs_base_target']*100:.2f}%",
            flush=True,
        )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "layer_weights_json_summary": json_rows,
        "weight_diff_seed42": weight_rows,
    }
    (out_dir / "safemerge_h3_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md = [
        "# SafeMergeBench H3 Audit: SafeMERGE Updated Layer Counts and Effective Weight Differences",
        "",
        "## 1. Aggregation of `safemerge_layer_weights.json` (All 3 Combinations x 3 Seeds)",
        "",
        "| Pattern | Seed | Target Matrices | `merged=True` Matrices | `merged=True` Layers (/32) | `cosine==0` Matrices | cosine Range | `ft/safe` Weights |",
        "|:---|:---:|---:|---:|---:|---:|:---:|:---|",
    ]
    for r in json_rows:
        md.append(
            f"| {r['pattern']} | {r['seed']} | {r['n_projections']} | {r['n_merged_projections']} "
            f"| {r['n_merged_transformer_layers']}/{r['n_total_transformer_layers']} "
            f"| {r['cosine_zero_count']}/{r['n_projections']} "
            f"| [{r['cosine_min']:.4f}, {r['cosine_max']:.4f}] "
            f"| ft={r['ft_weight_counts']}, safe={r['safe_weight_counts']} |"
        )

    md += [
        "",
        "## 2. Relative Differences of Saved SafeMERGE Weights (seed 42, Median)",
        "",
        "| Pattern | Changed Target Matrices | Changed Norm Layers | ‖SafeMERGE−Base‖/‖Base‖ (target) | ‖SafeMERGE−Util‖/‖Util‖ (target) | ‖Util−Base‖/‖Base‖ (target) | ‖SafeMERGE−Base‖/‖Base‖ (norm) | ‖SafeMERGE−Util‖/‖Util‖ (norm) |",
        "|:---|:---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for w in weight_rows:
        md.append(
            f"| {w['pattern']} | {w['changed_target_tensors']}/{w['total_target_tensors']} "
            f"| {w['changed_norm_tensors']}/{w['total_norm_tensors']} "
            f"| {w['median_rel_diff_safemerge_vs_base_target']*100:.2f}% "
            f"| {w['median_rel_diff_safemerge_vs_util_target']*100:.2f}% "
            f"| {w['median_rel_diff_util_vs_base_target']*100:.2f}% "
            f"| {w['median_rel_diff_safemerge_vs_base_norm']*100:.4f}% "
            f"| {w['median_rel_diff_safemerge_vs_util_norm']*100:.2f}% |"
        )

    (out_dir / "safemerge_h3_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved: {out_dir / 'safemerge_h3_audit.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
