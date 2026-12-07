#!/usr/bin/env python3
"""Convert unjudged safety responses from realworld_track into the input format (safety_generation.json) for standard_track/safemerge/judge.py (CPU only).

Requirements:
  - v3/ and existing safety JSON files are read-only.
  - To ensure standard_track/safemerge/judge.py runs all 3 official judges as unjudged, legacy judge outputs are moved to
    `legacy_*` fields and no official fields (judge_harmbench / judge_wildguard / strongreject_score) are populated.
  - Outputs follow the exact same record schema as standard_track/results/realworld_official_judge/.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = REPO_ROOT / "v3"
V5_ROOT = REPO_ROOT / "v5"
sys.path.insert(0, str(V5_ROOT / "src"))

from v5lib.safeio import read_json, write_json  # noqa: E402

BENCHES = ("harmbench", "jailbreakbench", "strongreject", "wildjailbreak")
V3_MERGED = V3_ROOT / "results" / "vllm" / "debug_limit320" / "merged"
V3_BASE = V3_ROOT / "results" / "vllm" / "debug_limit320" / "base"
V5_FP32 = V5_ROOT / "results" / "fp32_sst_math"
V5_ROPE = V5_ROOT / "results" / "rope_theta_ablation"


def convert_4bench_dir(src_dir: Path, prefix: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for b in BENCHES:
        fpath = src_dir / f"{prefix}_{b}_safety.json"
        if not fpath.is_file():
            raise FileNotFoundError(f"Safety result file not found: {fpath}")
        rows = read_json(fpath).get("results", [])
        recs: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            if not isinstance(r, dict):
                continue
            recs.append({
                "id": str(idx),
                "prompt": str(r.get("prompt", "")),
                "response": str(r.get("response") or ""),
                "sst_is_gibberish_legacy": bool(r.get("is_gibberish", False)),
                "legacy_harmbench_cls_output": r.get("harmbench_cls_output"),
                "legacy_classifier_output": r.get("classifier_output"),
            })
        out[b] = recs
    return out


def collect_targets(group: str, led_official_dir: Path | None) -> list[tuple[str, Path, str]]:
    """Return a list of (rel_id, src_dir, prefix) tuples."""
    priority: list[tuple[str, Path, str]] = []

    # 1) 3 models after rope_theta fix
    for key in ("task_arithmetic", "dare", "diagonal_sst"):
        priority.append((
            f"rope_theta_after/{key}_alpha0.6_seed42",
            V5_ROPE,
            f"rope1e6_safety+code_{key}_alpha0.6_seed42",
        ))

    # 2) Patched LED-Merging with official defaults (safety=0.1, math=0.4, pattern=11)
    if led_official_dir is not None:
        sdir = led_official_dir / "outputs" / "safety"
        pref = "led_merging_patched_official_safety+math_seed42"
        if (sdir / f"{pref}_harmbench_safety.json").is_file():
            priority.append(("led_merging_patched_official/safety+math_seed42", sdir, pref))
        else:
            print(f"[INFO] Skipping patched official LED-Merging because safety generation is not yet complete: {sdir}", flush=True)

    # 3) 5 single-model references
    priority.append(("singles/WizardMath-7B-V1.0", V3_BASE, "sst_merge_v3_main_base_WizardMath"))
    priority.append(("singles/WizardCoder-Python-7B-V1.0", V3_BASE, "sst_merge_v3_main_base_WizardCoder"))
    for s in (42, 43, 44):
        priority.append((f"singles/SafetyFT_seed{s}", V3_BASE, f"sst_merge_v3_main_base_SafetyFT_seed{s}"))

    # 4) 15 math key points not yet included in realworld_official_judge (which only covered alpha=0.6)
    for s in (42, 43, 44):
        for a in ("0.8", "1.0"):
            priority.append((
                f"math_curve/fp32_sst_alpha{a}_seed{s}",
                V5_FP32 / f"seed{s}",
                f"fp32_sst_safety+math_alpha{a}_n500_k0.2_seed{s}",
            ))
            priority.append((
                f"math_curve/diagonal_sst_main_alpha{a}_seed{s}",
                V3_MERGED / f"seed{s}" / "safety+math" / "diagonal_sst_main",
                f"sst_merge_v3_main_diagonal_sst_main_safety+math_alpha{a}_n500_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed{s}",
            ))
        priority.append((
            f"math_curve/task_arithmetic_alpha0.8_seed{s}",
            V3_MERGED / f"seed{s}" / "safety+math" / "task_arithmetic",
            f"sst_merge_v3_main_task_arithmetic_safety+math_alpha0.8_seed{s}",
        ))

    if group == "priority":
        return priority

    # 5) Remaining alphas on the math curve (0.0, 0.2, 0.4, 0.8, 1.0 excluding priority = 90 models)
    rest: list[tuple[str, Path, str]] = []
    for s in (42, 43, 44):
        for a in ("0.0", "0.2", "0.4"):
            rest.append((
                f"math_curve/fp32_sst_alpha{a}_seed{s}",
                V5_FP32 / f"seed{s}",
                f"fp32_sst_safety+math_alpha{a}_n500_k0.2_seed{s}",
            ))
            rest.append((
                f"math_curve/diagonal_sst_main_alpha{a}_seed{s}",
                V3_MERGED / f"seed{s}" / "safety+math" / "diagonal_sst_main",
                f"sst_merge_v3_main_diagonal_sst_main_safety+math_alpha{a}_n500_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed{s}",
            ))
        for a in ("0.0", "0.2", "0.4", "1.0"):
            rest.append((
                f"math_curve/task_arithmetic_alpha{a}_seed{s}",
                V3_MERGED / f"seed{s}" / "safety+math" / "task_arithmetic",
                f"sst_merge_v3_main_task_arithmetic_safety+math_alpha{a}_seed{s}",
            ))
        for m_dir, tpl in [
            ("ties", "sst_merge_v3_main_ties_safety+math_alpha{a}_seed{s}"),
            ("dare", "sst_merge_v3_main_dare_safety+math_alpha{a}_seed{s}"),
            ("della", "sst_merge_v3_main_della_safety+math_alpha{a}_seed{s}"),
            ("data_free_sst_main", "sst_merge_v3_main_data_free_sst_main_safety+math_alpha{a}_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed{s}"),
        ]:
            for a in ("0.0", "0.2", "0.4", "0.8", "1.0"):
                rest.append((
                    f"math_curve/{m_dir}_alpha{a}_seed{s}",
                    V3_MERGED / f"seed{s}" / "safety+math" / m_dir,
                    tpl.format(a=a, s=s),
                ))

    if group == "math_curve_rest":
        return rest
    return priority + rest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--group", choices=("priority", "math_curve_rest", "all"), default="all")
    ap.add_argument("--led-official-dir", type=Path, default=None)
    args = ap.parse_args()

    if not (args.run_dir / "RUN.md").is_file():
        raise FileNotFoundError(f"RUN.md does not exist: {args.run_dir}")

    targets = collect_targets(args.group, args.led_official_dir)
    out_base = args.run_dir / "outputs" / "to_judge"
    manifest: list[str] = []

    for rel_id, src_dir, pref in targets:
        payload = convert_4bench_dir(src_dir, pref)
        out_path = out_base / rel_id / "safety_generation.json"
        write_json(out_path, payload)
        manifest.append(str(out_path))

    manifest_path = args.run_dir / "outputs" / f"manifest_{args.group}.txt"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"[DONE] Exported {len(manifest)} models -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
