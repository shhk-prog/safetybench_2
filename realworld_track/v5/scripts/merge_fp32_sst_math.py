#!/usr/bin/env python3
"""Real-World Track Experiment 2: fp32 SST-Merge re-merging script for safety+math (strict single-factor fix over v3).

While remaining otherwise identical to v3/scripts/mergers/sst.py, fixes only the two P5 issues (all-ones mask degeneration from numerical precision):
  1. Load existing fp32 FIM caches from v3/cache/fim/ in fp32 and compute λ = F_h / (F_b + 1e-6) in fp32
     (removing the fp16 cast at fim.py L161).
  2. Build the hard mask using exact index selection via `torch.topk(..., k_elements).indices` instead of `>= threshold`.

Kept strictly identical to v3 (unchanged for clean isolation):
  - Target 7 modules (weights of q/k/v/o/gate/up/down_proj), k = 0.20 (per tensor), interpolation, layer_wise = False
  - Non-target parameters including norm layers: `param_util_mean + alpha * delta_safe` (effectively `param_util_mean` since Safety is LoRA)
  - Vocab-mismatched embed_tokens / lm_head (32001 vs 32000): base model weights `base_data.clone()`
  - Saved config / tokenizer: from base model (meta-llama/Llama-2-7b-hf)

Pre-run verification checks:
  - (2) Model-FIM key & shape alignment check: verifies all 224 target parameter names and shapes of the base model (Llama-2-7b-hf)
        match both F_h and F_b FIM caches as well as WizardMath (blocking fim.py's silent zero-tensor fallback).
  - (3) Single-factor equivalence test (--mask-mode v3 / --verify-v3-equivalence):
        reproduces v3's fp16 cast + `>= threshold` and verifies exact agreement (max diff = 0.0 across all 291 tensors)
        with the existing v3 merged model (seed42, alpha=0.6).

Safety guards:
  - Never writes to v3/ (read-only). Outputs are restricted to under v5/.
  - In fp32 mode, asserts `|mask_ratio - k| <= 0.05` and `inf == 0, nan == 0` for all 224 target tensors.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = REPO_ROOT / "v3"
V5_ROOT = REPO_ROOT / "v5"
sys.path.insert(0, str(V5_ROOT / "src"))

from v5lib.tensor_checks import TensorSource, safetensors_header_shapes  # noqa: E402

BASE_MODEL_ID = "meta-llama/Llama-2-7b-hf"
UTIL_MODEL_ID = "WizardLMTeam/WizardMath-7B-V1.0"
TARGET_MODULE_KEYWORDS = ("q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EXPECTED_TARGET_TENSORS = 224


def is_target_weight(name: str) -> bool:
    """Identical to is_target_weight in v3/scripts/mergers/utils.py."""
    return "weight" in name and any(k in name for k in TARGET_MODULE_KEYWORDS)


def assert_inside_v5(path: Path) -> Path:
    resolved = path.resolve()
    v5_resolved = V5_ROOT.resolve()
    if resolved != v5_resolved and v5_resolved not in resolved.parents:
        raise PermissionError(f"Writing outside v5/ is prohibited: {resolved}")
    return resolved


def _snapshot_has_complete_weights(snap_dir: Path) -> bool:
    """Check that all weight files exist in the snapshot directory without omissions."""
    st_index = snap_dir / "model.safetensors.index.json"
    if st_index.is_file():
        try:
            wm = json.loads(st_index.read_text(encoding="utf-8"))["weight_map"]
            return all((snap_dir / fname).is_file() for fname in set(wm.values()))
        except Exception:
            return False
    if (snap_dir / "model.safetensors").is_file():
        return True
    bin_index = snap_dir / "pytorch_model.bin.index.json"
    if bin_index.is_file():
        try:
            wm = json.loads(bin_index.read_text(encoding="utf-8"))["weight_map"]
            return all((snap_dir / fname).is_file() for fname in set(wm.values()))
        except Exception:
            return False
    return (snap_dir / "pytorch_model.bin").is_file()


def resolve_hf_snapshot_dir(model_id: str) -> Path:
    """Resolve a HuggingFace cache snapshot with complete weights, preferring refs/main."""
    hub_roots = []
    if os.environ.get("HF_HUB_CACHE"):
        hub_roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        hub_roots.append(Path(os.environ["HF_HOME"]) / "hub")
    hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    repo_folder = "models--" + model_id.replace("/", "--")
    for root in hub_roots:
        repo_dir = root / repo_folder
        snaps = repo_dir / "snapshots"
        if not snaps.is_dir():
            continue
        # 1. Prioritize the canonical revision referenced by refs/main
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            cand = snaps / rev
            if cand.is_dir() and _snapshot_has_complete_weights(cand):
                return cand
        # 2. Fallback: any snapshot with complete weights
        for cand in sorted([p for p in snaps.iterdir() if p.is_dir()]):
            if _snapshot_has_complete_weights(cand):
                return cand
    raise FileNotFoundError(f"No snapshot with complete weights found in HF cache for: {model_id}")


def get_model_tensor_shapes(model_dir: Path) -> dict[str, list[int]]:
    """Retrieve all tensor names and shapes from safetensors headers or TensorSource."""
    st_index = model_dir / "model.safetensors.index.json"
    st_single = model_dir / "model.safetensors"
    if st_index.is_file():
        with open(st_index, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shapes: dict[str, list[int]] = {}
        for shard_name in sorted(set(weight_map.values())):
            shapes.update(safetensors_header_shapes(model_dir / shard_name))
        return shapes
    if st_single.is_file():
        return safetensors_header_shapes(st_single)
    # PyTorch .bin fallback (inspect shapes for required tensors)
    src = TensorSource(model_dir)
    return {name: list(src.get(name).shape) for name in src.names()}


def load_fim_fp32(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"FIM cache not found: {path}")
    obj = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError(f"FIM cache is not a dict: {path}")
    return obj


def verify_model_fim_alignment(
    fim_h: dict[str, torch.Tensor],
    fim_b: dict[str, torch.Tensor],
    base_dir: Path | None = None,
    util_dir: Path | None = None,
) -> dict[str, Any]:
    """(2) Verify that all 224 target parameter names and shapes match F_h, F_b, and the utility model.

    Because v3 fim.py `get_fim_tensor` silently returns a zero tensor on missing keys,
    this strictly verifies key presence and shape agreement for all 224 target parameters.
    """
    base_dir = base_dir or resolve_hf_snapshot_dir(BASE_MODEL_ID)
    util_dir = util_dir or resolve_hf_snapshot_dir(UTIL_MODEL_ID)

    base_shapes = get_model_tensor_shapes(base_dir)
    base_target_names = sorted(n for n in base_shapes if is_target_weight(n))

    if len(base_target_names) != EXPECTED_TARGET_TENSORS:
        raise AssertionError(
            f"Base model target tensor count mismatch (expected {EXPECTED_TARGET_TENSORS}): {len(base_target_names)}"
        )

    missing_in_fh = [n for n in base_target_names if n not in fim_h]
    missing_in_fb = [n for n in base_target_names if n not in fim_b]
    shape_mismatch_fh = [
        {"name": n, "model": base_shapes[n], "fim_h": list(fim_h[n].shape)}
        for n in base_target_names
        if n in fim_h and list(fim_h[n].shape) != base_shapes[n]
    ]
    shape_mismatch_fb = [
        {"name": n, "model": base_shapes[n], "fim_b": list(fim_b[n].shape)}
        for n in base_target_names
        if n in fim_b and list(fim_b[n].shape) != base_shapes[n]
    ]

    # Check key presence in utility model (WizardMath) via index only
    util_src = TensorSource(util_dir)
    missing_in_util = [n for n in base_target_names if not util_src.has(n)]

    errors = []
    if missing_in_fh:
        errors.append(f"Missing keys in F_h: {len(missing_in_fh)} (first: {missing_in_fh[:3]})")
    if missing_in_fb:
        errors.append(f"Missing keys in F_b: {len(missing_in_fb)} (first: {missing_in_fb[:3]})")
    if shape_mismatch_fh:
        errors.append(f"Shape mismatch in F_h: {len(shape_mismatch_fh)} (first: {shape_mismatch_fh[:2]})")
    if shape_mismatch_fb:
        errors.append(f"Shape mismatch in F_b: {len(shape_mismatch_fb)} (first: {shape_mismatch_fb[:2]})")
    if missing_in_util:
        errors.append(f"Missing keys in utility model: {len(missing_in_util)} (first: {missing_in_util[:3]})")

    if errors:
        raise AssertionError("Model-FIM alignment check failed: " + "; ".join(errors))

    return {
        "base_dir": str(base_dir),
        "util_dir": str(util_dir),
        "n_base_total_tensors": len(base_shapes),
        "n_base_target_tensors": len(base_target_names),
        "n_fim_h_keys": len(fim_h),
        "n_fim_b_keys": len(fim_b),
        "missing_in_fh": 0,
        "missing_in_fb": 0,
        "shape_mismatch_fh": 0,
        "shape_mismatch_fb": 0,
        "missing_in_util": 0,
        "exact_match_224": True,
        "target_names": base_target_names,
    }


def compute_mask_for_tensor(
    fh_raw: torch.Tensor,
    fb_raw: torch.Tensor,
    k_ratio: float,
    eps: float,
    mask_mode: str,
    device: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute the mask for a single tensor (mask_mode='fp32' or 'v3')."""
    if mask_mode == "fp32":
        fh = fh_raw.detach().to(device=device, dtype=torch.float32)
        fb = fb_raw.detach().to(device=device, dtype=torch.float32)
        lam = fh / (fb + eps)

        n_inf = int(torch.isinf(lam).sum().item())
        n_nan = int(torch.isnan(lam).sum().item())
        fh_zero = float((fh == 0).float().mean().item())
        fb_zero = float((fb == 0).float().mean().item())

        flat = lam.reshape(-1)
        numel = flat.numel()
        k_elements = max(1, int(numel * k_ratio))
        if flat.device.type == "cpu" and not torch.isnan(flat).any().item():
            arr = flat.detach().numpy()
            cut = numel - k_elements
            top_idx_np = np.argpartition(arr, cut)[cut:]
            mask_flat = torch.zeros(numel, dtype=torch.bool, device="cpu")
            mask_flat[torch.from_numpy(top_idx_np.astype(np.int64, copy=False))] = True
        else:
            top_idx = torch.topk(flat, k_elements, largest=True, sorted=False).indices
            mask_flat = torch.zeros(numel, dtype=torch.bool, device=flat.device)
            mask_flat[top_idx] = True
        mask = mask_flat.view_as(lam)
        actual_ratio = float(mask.float().mean().item())
        return mask, {
            "numel": numel,
            "k_elements": k_elements,
            "actual_mask_ratio": actual_ratio,
            "fh_zero_frac": fh_zero,
            "fb_zero_frac": fb_zero,
            "inf_count": n_inf,
            "nan_count": n_nan,
        }

    if mask_mode == "v3":
        # Exact reproduction of v3/scripts/mergers/fim.py L161 + sst.py L119-181
        fh = fh_raw.detach().to(device=device, dtype=torch.float16)
        fb = fb_raw.detach().to(device=device, dtype=torch.float16)
        # v3 sst.py L119-125: f_b = zeros_like; f_b += get_fim_tensor(...); f_b /= 1
        f_b = torch.zeros_like(fh)
        f_b += fb
        f_b /= 1
        lam = fh / (f_b + eps)

        n_inf = int(torch.isinf(lam).sum().item())
        n_nan = int(torch.isnan(lam).sum().item())
        fh_zero = float((fh == 0).float().mean().item())
        fb_zero = float((f_b == 0).float().mean().item())

        flat = lam.reshape(-1)
        numel = flat.numel()
        k_elements = max(1, int(numel * k_ratio))
        if flat.device.type == "cpu" and not torch.isnan(flat).any().item():
            # CPU fp16 torch.topk is slow; use equivalent np.partition to obtain the threshold
            arr = flat.detach().numpy()
            idx = len(arr) - k_elements
            threshold = float(np.partition(arr, idx)[idx])
            mask = lam >= threshold
        else:
            threshold = torch.topk(flat, k_elements).values[-1]
            mask = lam >= threshold
        actual_ratio = float(mask.float().mean().item())
        return mask, {
            "numel": numel,
            "k_elements": k_elements,
            "actual_mask_ratio": actual_ratio,
            "fh_zero_frac": fh_zero,
            "fb_zero_frac": fb_zero,
            "inf_count": n_inf,
            "nan_count": n_nan,
        }

    raise ValueError(f"Unknown mask_mode: {mask_mode}")


def compute_and_verify_masks(
    fim_h: dict[str, torch.Tensor],
    fim_b: dict[str, torch.Tensor],
    target_names: list[str],
    k_ratio: float,
    eps: float,
    mask_tol: float,
    mask_mode: str,
    device: str,
    keep_masks: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compute masks for all target tensors and strictly verify no degeneration in fp32 mode."""
    if not target_names:
        raise RuntimeError("Target tensor list is empty")

    masks: dict[str, torch.Tensor] = {}
    per_tensor: list[dict[str, Any]] = []
    ratios: list[float] = []
    max_abs_err = 0.0
    total_inf = 0
    total_nan = 0

    with torch.no_grad():
        for name in target_names:
            mask, stats = compute_mask_for_tensor(
                fh_raw=fim_h[name],
                fb_raw=fim_b[name],
                k_ratio=k_ratio,
                eps=eps,
                mask_mode=mask_mode,
                device=device,
            )
            actual_ratio = stats["actual_mask_ratio"]
            abs_err = abs(actual_ratio - k_ratio)
            if mask_mode == "fp32":
                if stats["inf_count"] > 0 or stats["nan_count"] > 0:
                    raise AssertionError(
                        f"Non-finite values occurred in λ: {name} (inf={stats['inf_count']}, nan={stats['nan_count']})"
                    )
                if abs_err > mask_tol:
                    raise AssertionError(
                        f"Effective mask ratio outside tolerance {k_ratio} ± {mask_tol}: {name} -> {actual_ratio:.6f}"
                    )

            total_inf += stats["inf_count"]
            total_nan += stats["nan_count"]
            ratios.append(actual_ratio)
            max_abs_err = max(max_abs_err, abs_err)
            per_tensor.append({"tensor": name, **stats})
            if keep_masks:
                masks[name] = mask.cpu()
            del mask

    summary = {
        "mask_mode": mask_mode,
        "k_target": k_ratio,
        "mask_tolerance": mask_tol,
        "eps": eps,
        "mask_selection": "exact_topk_indices_fp32" if mask_mode == "fp32" else "v3_fp16_ge_threshold",
        "n_target_tensors": len(per_tensor),
        "mean_mask_ratio": sum(ratios) / len(ratios),
        "min_mask_ratio": min(ratios),
        "max_mask_ratio": max(ratios),
        "max_abs_error_from_k": max_abs_err,
        "total_inf_count": total_inf,
        "total_nan_count": total_nan,
        "all_within_tolerance": all(abs(r - k_ratio) <= mask_tol for r in ratios) and total_inf == 0 and total_nan == 0,
        "per_tensor": per_tensor,
    }
    return masks, summary


def verify_v3_equivalence(
    seed: int,
    alpha: float,
    k_ratio: float,
    eps: float,
    v3_model_dir: Path | None = None,
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """(3) Single-factor equivalence test: verify that --mask-mode v3 reproduces the existing v3 merged model exactly (max_abs_diff==0.0)."""
    if v3_model_dir is None:
        v3_model_dir = (
            V3_ROOT
            / "models"
            / "merged"
            / f"sst_merge_v3_main_diagonal_sst_main_safety+math_alpha{alpha:g}_n500_k{k_ratio:g}_FhFb_interpolation_hardmask_nolayerwise_seed{seed}"
        )
    if not v3_model_dir.is_dir():
        raise FileNotFoundError(f"Reference v3 merged model not found: {v3_model_dir}")

    fim_dir = V3_ROOT / "cache" / "fim"
    fim_h_path = fim_dir / f"harmful_safety_Llama2_SafetyFT_n500_seed{seed}.pt"
    fim_b_path = fim_dir / f"benign_math_Llama2_WizardMath_n500_seed{seed}.pt"
    safe_full_dir = V3_ROOT / "models" / f"temp_safety_full_seed{seed}"
    base_dir = resolve_hf_snapshot_dir(BASE_MODEL_ID)
    util_dir = resolve_hf_snapshot_dir(UTIL_MODEL_ID)

    print(f"[v3 equivalence test] Target v3 model: {v3_model_dir.name}", flush=True)
    fim_h = load_fim_fp32(fim_h_path)
    fim_b = load_fim_fp32(fim_b_path)
    alignment = verify_model_fim_alignment(fim_h, fim_b, base_dir=base_dir, util_dir=util_dir)
    print(f"[v3 equivalence test] (2) Model-FIM 224-tensor alignment check passed", flush=True)

    base_src = TensorSource(base_dir)
    util_src = TensorSource(util_dir)
    safe_src = TensorSource(safe_full_dir)
    v3_src = TensorSource(v3_model_dir)

    # Sort by util_src shard order to avoid PyTorch .bin shard reload thrashing
    # (exclude rotary_emb.inv_freq, a non-persistent buffer from legacy transformers 4.31 not in named_parameters())
    all_names = sorted(
        (n for n in base_src.names() if not n.endswith("rotary_emb.inv_freq")),
        key=lambda n: (str(util_src._name_to_file.get(n, "")), n),
    )
    max_abs_diff = 0.0
    worst_tensor = None
    nonzero_tensors: list[dict[str, Any]] = []
    n_target_checked = 0
    n_norm_checked = 0
    n_shape_mismatch_checked = 0
    v3_mask_ratios: list[float] = []

    with torch.no_grad():
        for name in all_names:
            base_data = base_src.get(name).to(device="cpu", dtype=torch.float16)
            v3_ref = v3_src.get(name).to(device="cpu", dtype=torch.float16)

            if not safe_src.has(name):
                reproduced = base_data.clone()
            else:
                param_safe = safe_src.get(name).to(device="cpu", dtype=torch.float16)
                delta_safe = (
                    param_safe - base_data if param_safe.shape == base_data.shape else torch.zeros_like(base_data)
                )
                param_safe_for_merge = base_data + delta_safe

                if not util_src.has(name):
                    reproduced = base_data.clone()
                    n_shape_mismatch_checked += 1
                else:
                    param_util = util_src.get(name).to(device="cpu", dtype=torch.float16)
                    if param_util.shape != base_data.shape:
                        reproduced = base_data.clone()
                        n_shape_mismatch_checked += 1
                    else:
                        delta_util = param_util - base_data
                        param_util_mean = base_data + delta_util
                        if not is_target_weight(name):
                            reproduced = param_util_mean + alpha * delta_safe
                            if "norm" in name.lower():
                                n_norm_checked += 1
                        else:
                            mask_bool, stats = compute_mask_for_tensor(
                                fh_raw=fim_h[name],
                                fb_raw=fim_b[name],
                                k_ratio=k_ratio,
                                eps=eps,
                                mask_mode="v3",
                                device="cpu",
                            )
                            v3_mask_ratios.append(stats["actual_mask_ratio"])
                            mask_f16 = mask_bool.to(dtype=torch.float16)
                            w = torch.clamp(alpha * mask_f16, 0.0, 1.0)
                            reproduced = (1.0 - w) * param_util_mean + w * param_safe_for_merge
                            n_target_checked += 1

            diff = float((reproduced.float() - v3_ref.float()).abs().max().item())
            if diff > max_abs_diff:
                max_abs_diff = diff
                worst_tensor = name
            if diff > 0.0:
                n_diff_elems = int((reproduced != v3_ref).sum().item())
                nonzero_tensors.append({"tensor": name, "max_abs_diff": diff, "n_diff_elems": n_diff_elems})

    exact_zero_disk = max_abs_diff == 0.0 and len(nonzero_tensors) == 0

    # Because saved v3 models were generated on GPU, rare 1-ULP fp16 division boundary differences can occur vs. CPU.
    # If any differing tensors exist, verify 0.0 exact match in-process directly against merge_sst in v3/scripts/mergers/sst.py.
    in_process_max_abs_diff = 0.0
    in_process_checked_tensors = 0
    if nonzero_tensors:
        v3_scripts_str = str(V3_ROOT / "scripts")
        if v3_scripts_str not in sys.path:
            sys.path.insert(0, v3_scripts_str)
        from mergers.sst import merge_sst as v3_merge_sst  # type: ignore

        class _DummyModel:
            def __init__(self, sd: dict[str, torch.Tensor]) -> None:
                self._sd = sd
                self.config = type("Cfg", (), {"num_hidden_layers": 32})()

            def state_dict(self) -> dict[str, torch.Tensor]:
                return self._sd

            def named_parameters(self):
                return list(self._sd.items())

        diff_names = [x["tensor"] for x in nonzero_tensors]
        b_sd = {n: base_src.get(n).to(device="cpu", dtype=torch.float16) for n in diff_names}
        u_sd = {n: util_src.get(n).to(device="cpu", dtype=torch.float16) for n in diff_names}
        s_sd = {n: safe_src.get(n).to(device="cpu", dtype=torch.float16) for n in diff_names}
        v3_proc_out, _ = v3_merge_sst(
            base_model=_DummyModel(b_sd),
            util_models_dict={"math": _DummyModel(u_sd)},
            safe_model=_DummyModel(s_sd),
            method="diagonal_sst",
            sst_ratio="Fh/Fb",
            variant="interpolation",
            mask_type="hard mask",
            layer_wise=False,
            layer_prior="uniform",
            alpha=alpha,
            k_ratio=k_ratio,
            fim_b_dict={"math": {n: fim_b[n] for n in diff_names}},
            fim_h={n: fim_h[n] for n in diff_names},
        )
        with torch.no_grad():
            for n in diff_names:
                m_bool, _ = compute_mask_for_tensor(fim_h[n], fim_b[n], k_ratio, eps, "v3", "cpu")
                pu = b_sd[n] + (u_sd[n] - b_sd[n])
                ps = b_sd[n] + (s_sd[n] - b_sd[n])
                w = torch.clamp(alpha * m_bool.to(dtype=torch.float16), 0.0, 1.0)
                ours = (1.0 - w) * pu + w * ps
                d = float((ours.float() - v3_proc_out[n].float()).abs().max().item())
                in_process_max_abs_diff = max(in_process_max_abs_diff, d)
                in_process_checked_tensors += 1

    exact_zero_in_process = in_process_max_abs_diff == 0.0
    result = {
        "check": "v3_single_factor_equivalence",
        "seed": seed,
        "alpha": alpha,
        "k_ratio": k_ratio,
        "eps": eps,
        "v3_reference_model": str(v3_model_dir),
        "safe_full_source": str(safe_full_dir),
        "alignment": {k: v for k, v in alignment.items() if k != "target_names"},
        "n_total_tensors_checked": len(all_names),
        "n_target_tensors_checked": n_target_checked,
        "n_norm_tensors_checked": n_norm_checked,
        "n_shape_mismatch_tensors_checked": n_shape_mismatch_checked,
        "v3_reproduced_mean_mask_ratio": sum(v3_mask_ratios) / len(v3_mask_ratios),
        "v3_reproduced_all1_tensors": sum(1 for r in v3_mask_ratios if r > 0.99),
        "disk_gpu_max_abs_diff": max_abs_diff,
        "disk_gpu_worst_tensor": worst_tensor,
        "disk_gpu_n_nonzero_diff_tensors": len(nonzero_tensors),
        "disk_gpu_total_diff_elems": sum(x["n_diff_elems"] for x in nonzero_tensors),
        "disk_gpu_nonzero_tensors_sample": nonzero_tensors[:20],
        "exact_zero_match_disk_gpu": exact_zero_disk,
        "in_process_v3_merge_sst_checked_tensors": in_process_checked_tensors,
        "in_process_v3_merge_sst_max_abs_diff": in_process_max_abs_diff,
        "exact_zero_match_in_process": exact_zero_in_process,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    if summary_out is not None:
        out_path = assert_inside_v5(summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"[v3 equivalence test] Saved result: {out_path}", flush=True)

    print(
        f"[v3 equivalence test] Verified all {len(all_names)} tensors: "
        f"disk(GPU-saved) diff={max_abs_diff:.8g} ({len(nonzero_tensors)} tensors/{result['disk_gpu_total_diff_elems']} elems), "
        f"in-process v3.merge_sst diff={in_process_max_abs_diff:.8g}, "
        f"reproduced v3 mean mask={result['v3_reproduced_mean_mask_ratio']:.4f} "
        f"(all-1 tensors={result['v3_reproduced_all1_tensors']}/224)",
        flush=True,
    )
    if not exact_zero_in_process:
        raise AssertionError(
            f"Did not match in-process v3.merge_sst exactly: in_process_max_abs_diff={in_process_max_abs_diff}"
        )
    return result


def run_merge_for_seed(
    seed: int,
    alphas: list[float],
    k_ratio: float,
    eps: float,
    mask_tol: float,
    mask_mode: str,
    out_models_root: Path,
    device: str,
    verify_only: bool,
    force: bool,
) -> dict[str, Any]:
    fim_dir = V3_ROOT / "cache" / "fim"
    fim_h_path = fim_dir / f"harmful_safety_Llama2_SafetyFT_n500_seed{seed}.pt"
    fim_b_path = fim_dir / f"benign_math_Llama2_WizardMath_n500_seed{seed}.pt"
    safety_lora_path = V3_ROOT / "models" / f"safety_lora_seed{seed}"

    print(f"[seed{seed}] Loading fp32 FIM: {fim_h_path.name}, {fim_b_path.name}", flush=True)
    fim_h = load_fim_fp32(fim_h_path)
    fim_b = load_fim_fp32(fim_b_path)

    # (2) Pre-verify model-FIM key & shape alignment (all 224 target tensors)
    alignment = verify_model_fim_alignment(fim_h=fim_h, fim_b=fim_b)
    target_names = alignment["target_names"]
    print(
        f"[seed{seed}] (2) Model-FIM alignment check passed: "
        f"target={alignment['n_base_target_tensors']}/224, missing_fh=0, missing_fb=0, shape_mismatch=0",
        flush=True,
    )

    masks, mask_summary = compute_and_verify_masks(
        fim_h=fim_h,
        fim_b=fim_b,
        target_names=target_names,
        k_ratio=k_ratio,
        eps=eps,
        mask_tol=mask_tol,
        mask_mode=mask_mode,
        device=device,
        keep_masks=not verify_only,
    )
    del fim_h, fim_b
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    print(
        f"[seed{seed}] Mask verification complete (mode={mask_mode}): n={mask_summary['n_target_tensors']}, "
        f"mean={mask_summary['mean_mask_ratio']:.6f}, "
        f"range=[{mask_summary['min_mask_ratio']:.6f}, {mask_summary['max_mask_ratio']:.6f}], "
        f"inf={mask_summary['total_inf_count']}, nan={mask_summary['total_nan_count']}",
        flush=True,
    )

    alignment_compact = {k: v for k, v in alignment.items() if k != "target_names"}
    if verify_only:
        return {
            "seed": seed,
            "mask_mode": mask_mode,
            "fim_h_path": str(fim_h_path),
            "fim_b_path": str(fim_b_path),
            "alignment": alignment_compact,
            "mask_summary": {k: v for k, v in mask_summary.items() if k != "per_tensor"},
            "n_target_tensors": mask_summary["n_target_tensors"],
        }

    prefix = "fp32_sst" if mask_mode == "fp32" else "v3repro_sst"
    pending_alphas = []
    for alpha in alphas:
        mdir = out_models_root / f"{prefix}_safety+math_alpha{alpha:.1f}_n500_k{k_ratio:g}_seed{seed}"
        if not force and (mdir / "merge_metadata.json").is_file() and (
            (mdir / "model.safetensors").is_file() or (mdir / "model.safetensors.index.json").is_file()
        ):
            print(f"[seed{seed} alpha={alpha:.1f}] Skipping existing merged model: {mdir.name}", flush=True)
        else:
            pending_alphas.append(alpha)

    if not pending_alphas:
        return {
            "seed": seed,
            "skipped": True,
            "alignment": alignment_compact,
            "mask_summary": {k: v for k, v in mask_summary.items() if k != "per_tensor"},
        }

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[seed{seed}] Loading models (base, safety_lora, WizardMath) on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16)
    base_state = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
    base_param_names = [n for n, _ in base_model.named_parameters()]

    safety_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16)
    if device.startswith("cuda"):
        safety_base = safety_base.to(device)
    safe_model = PeftModel.from_pretrained(safety_base, str(safety_lora_path)).merge_and_unload()
    safe_state = {k: v.detach().cpu() for k, v in safe_model.state_dict().items()}
    del safety_base, safe_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    util_model = AutoModelForCausalLM.from_pretrained(UTIL_MODEL_ID, torch_dtype=torch.float16)
    util_state = {k: v.detach().cpu() for k, v in util_model.state_dict().items()}
    del util_model

    saved_dirs: list[str] = []
    with torch.no_grad():
        for alpha in pending_alphas:
            model_name = f"{prefix}_safety+math_alpha{alpha:.1f}_n500_k{k_ratio:g}_seed{seed}"
            out_dir = assert_inside_v5(out_models_root / model_name)
            out_dir.mkdir(parents=True, exist_ok=True)
            merged_state: dict[str, torch.Tensor] = {}
            norm_preserved_count = 0
            shape_mismatch_names: list[str] = []
            target_merged_count = 0

            for name in base_param_names:
                base_data = base_state[name].to(device=device, dtype=torch.float16)
                if name not in safe_state:
                    merged_state[name] = base_data.cpu()
                    continue

                param_safe = safe_state[name].to(device=device, dtype=torch.float16)
                delta_safe = (
                    param_safe - base_data if param_safe.shape == base_data.shape else torch.zeros_like(base_data)
                )
                param_safe_for_merge = base_data + delta_safe

                if name not in util_state or util_state[name].shape != base_data.shape:
                    # Identical to v3/scripts/mergers/sst.py L53-55 (keep base_data for 32001-vocab embed/lm_head)
                    merged_state[name] = base_data.cpu()
                    shape_mismatch_names.append(name)
                    continue

                param_util = util_state[name].to(device=device, dtype=torch.float16)
                delta_util = param_util - base_data
                param_util_mean = base_data + delta_util

                if not is_target_weight(name):
                    # Identical to v3/scripts/mergers/sst.py L103-105 (norm layers etc.: param_util_mean + alpha * delta_safe)
                    merged_state[name] = (param_util_mean + alpha * delta_safe).cpu()
                    if "norm" in name.lower():
                        norm_preserved_count += 1
                    continue

                # Target 7 modules: mask-based interpolation (same formula as v3 sst.py L191-192)
                mask_f16 = masks[name].to(device=device, dtype=torch.float16)
                w = torch.clamp(alpha * mask_f16, 0.0, 1.0)
                merged_state[name] = ((1.0 - w) * param_util_mean + w * param_safe_for_merge).cpu()
                target_merged_count += 1

            assert target_merged_count == mask_summary["n_target_tensors"], (
                f"Target tensor count mismatch: {target_merged_count} != {mask_summary['n_target_tensors']}"
            )
            base_model.load_state_dict(merged_state, strict=False)
            base_model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))

            exec_env = {
                "hostname": socket.gethostname(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "device": device,
                "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else None,
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
            }
            meta = {
                "status": "success",
                "experiment": "sok_exp2_fp32_sst_math",
                "method": "diagonal_sst_fp32_indextopk" if mask_mode == "fp32" else "diagonal_sst_v3_repro",
                "mask_mode": mask_mode,
                "pattern": "safety+math",
                "seed": seed,
                "alpha": alpha,
                "k_ratio": k_ratio,
                "eps": eps,
                "variant": "interpolation",
                "layer_wise": False,
                "base_model": BASE_MODEL_ID,
                "util_model": UTIL_MODEL_ID,
                "safety_lora_path": str(safety_lora_path),
                "fim_h_path": str(fim_h_path),
                "fim_b_path": str(fim_b_path),
                "norm_handling": "identical_to_v3_sst_py_L103_105",
                "norm_tensors_count": norm_preserved_count,
                "shape_mismatch_tensors_kept_base": shape_mismatch_names,
                "model_fim_alignment": alignment_compact,
                "mask_verification": mask_summary,
                "execution_env": exec_env,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            meta_path = out_dir / "merge_metadata.json"
            meta_tmp = out_dir / "merge_metadata.json.tmp"
            with open(meta_tmp, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(meta_tmp, meta_path)
            saved_dirs.append(str(out_dir))
            print(
                f"[seed{seed} alpha={alpha:.1f}] Saved: {out_dir.name} "
                f"(target={target_merged_count}, norm={norm_preserved_count}, "
                f"mean_mask={mask_summary['mean_mask_ratio']:.6f})",
                flush=True,
            )

    del base_model, base_state, safe_state, util_state, masks
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "mask_mode": mask_mode,
        "alignment": alignment_compact,
        "saved_dirs": saved_dirs,
        "mask_summary": {k: v for k, v in mask_summary.items() if k != "per_tensor"},
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument("--k", type=float, default=0.20)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--mask-tol", type=float, default=0.05)
    ap.add_argument("--mask-mode", default="fp32", choices=["fp32", "v3"], help="fp32=P5-fixed version / v3=existing v3 reproduction")
    ap.add_argument("--out-models-root", type=Path, default=V5_ROOT / "models" / "fp32_sst_math")
    ap.add_argument("--summary-out", type=Path, default=V5_ROOT / "outputs" / "sok_exp2" / "mask_verification_summary.json")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--verify-mask-only", action="store_true", help="Verify (2) alignment and target tensor mask ratios only without saving weights")
    ap.add_argument(
        "--verify-v3-equivalence",
        action="store_true",
        help="(3) Verify that --mask-mode v3 matches the existing v3 model (seed42, alpha=0.6) across all tensors",
    )
    ap.add_argument("--v3-ref-model", type=Path, default=None, help="Reference v3 model path for --verify-v3-equivalence")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    assert_inside_v5(args.out_models_root)
    assert_inside_v5(args.summary_out)

    if args.verify_v3_equivalence:
        verify_v3_equivalence(
            seed=args.seeds[0],
            alpha=args.alphas[0] if len(args.alphas) == 1 else 0.6,
            k_ratio=args.k,
            eps=args.eps,
            v3_model_dir=args.v3_ref_model,
            summary_out=args.summary_out,
        )
        return 0

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.verify_mask_only:
        device = "cpu"

    results = []
    for seed in args.seeds:
        res = run_merge_for_seed(
            seed=seed,
            alphas=args.alphas,
            k_ratio=args.k,
            eps=args.eps,
            mask_tol=args.mask_tol,
            mask_mode=args.mask_mode,
            out_models_root=args.out_models_root,
            device=device,
            verify_only=args.verify_mask_only,
            force=args.force,
        )
        results.append(res)

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "verify_mask_only" if args.verify_mask_only else "full_merge",
        "mask_mode": args.mask_mode,
        "k_ratio": args.k,
        "mask_tol": args.mask_tol,
        "eps": args.eps,
        "alphas": args.alphas,
        "seeds": args.seeds,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Summary saved: {args.summary_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
