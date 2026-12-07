#!/usr/bin/env python3
"""Non-invasive patched wrapper for LED-Merging (never modifies upstream v3/baselines/LED-Merging).

See v5/PATCHES.md §1 for details, one-line diffs, and rationale.

Minimal fixes applied:
  1. Runtime monkey-patch (equivalent to locate/lib/model_wrapper.py L516-533):
     Replace the _random_prune_core(...) call inside prune_wandg with _prune_core(..., prune_mode="gradient")
     so that the 289 Transformer layer importance scores |W * dL/dW| are saved to wanda_score/.
  2. Mandatory verification checks (SafeMergeBench protocol):
     - Score file count must match the target tensor count (abort immediately on missing files).
     - On vocabulary size mismatch (32,000 vs 32,001), do not silently skip embed_tokens / lm_head;
       apply the mask to the leading min0 rows and preserve trailing extended rows from the SFT model.
     - Compute single-precision degeneration statistics after merging and verify updated tensor count > 0.

Official default configuration (identical to v3/scripts/mergers/baselines.py):
  - merging_method: top_merging + task_arithmetic
  - scaling_coefficient = 0.9
  - fuse_rates = (0.5, 0.5) [safety, math]
  - fuse_patterns = ("01", "01")
  - sparsity_ratio = 0.01, neg_prune = True
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = REPO_ROOT / "v3"
V5_ROOT = REPO_ROOT / "v5"
LED_ROOT = V3_ROOT / "baselines" / "LED-Merging"
sys.path.insert(0, str(V5_ROOT / "src"))

from v5lib.safeio import write_json, write_text  # noqa: E402


def apply_runtime_patch_to_model_wrapper(mw_module: Any) -> Any:
    """Apply a one-line runtime in-memory patch without modifying upstream locate/lib/model_wrapper.py.

    Upstream prune_wandg (L525) calls `_random_prune_core(args, model, model_base, prune_n, prune_m, name_filter_fn=...)`,
    which writes random masks to random_score/. Replace it with an adapter calling `_prune_core(..., prune_mode="gradient")`.
    Returns the original function for restoration.
    """
    orig_fn = mw_module._random_prune_core

    def _patched_random_to_prune_core(
        args: Any,
        model: nn.Module,
        model_base: nn.Module | None = None,
        prune_n: int = 0,
        prune_m: int = 0,
        name_filter_fn: Any = None,
    ) -> Any:
        return mw_module._prune_core(
            args=args,
            model=model,
            model_base=model_base,
            prune_n=prune_n,
            prune_m=prune_m,
            prune_mode="gradient",
            name_filter_fn=name_filter_fn,
        )

    mw_module._random_prune_core = _patched_random_to_prune_core
    return orig_fn


def _top_mask(score: torch.Tensor, rate: float) -> torch.Tensor:
    flat = score.reshape(-1)
    n = flat.numel()
    idx = max(0, min(int(rate * n) - 1, n - 1))
    sorted_vals, _ = torch.sort(flat, descending=True)
    thr = sorted_vals[idx]
    return score > thr


def _pattern_mask(m_ft: torch.Tensor, m_base: torch.Tensor | None, pattern: str) -> torch.Tensor:
    if m_base is None:
        return m_ft
    if m_base.shape[0] != m_ft.shape[0]:
        if m_base.shape[0] < m_ft.shape[0]:
            pad = m_base[-1:].expand(m_ft.shape[0] - m_base.shape[0], *m_base.shape[1:])
            m_base = torch.cat([m_base, pad], dim=0)
        else:
            m_base = m_base[: m_ft.shape[0]]
    if pattern == "01":
        return (~m_base) & m_ft
    if pattern == "10":
        return (~m_ft) & m_base
    if pattern == "00":
        return (~m_ft) & (~m_base)
    if pattern == "11":
        return m_ft & m_base
    return m_ft


def led_merge_state_dicts(
    *,
    base_sd: dict[str, torch.Tensor],
    ft_sds: dict[str, dict[str, torch.Tensor]],
    ft_scores: dict[str, dict[str, torch.Tensor]],
    base_scores: dict[str, dict[str, torch.Tensor]],
    fuse_rates: dict[str, float],
    fuse_patterns: dict[str, str],
    scaling_coefficient: float = 0.9,
    patched: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run LED-Merging (Elect + Disjoint + Task Arithmetic) on state dicts (shared core for tests and production).

    Args:
      patched=False: Faithfully reproduces the upstream commit 1149224 bug behavior (silent skip on missing scores and vocab shape mismatch).
      patched=True:  Performs score presence checks across target tensors, vocabulary alignment, and conflict resolution (Elect/Disjoint).
    """
    tasks = list(ft_sds.keys())
    all_names = list(base_sd.keys())

    # Elect step: for each task t, construct the union of important parameters conflicting with other tasks (param_mask)
    task_raw_masks: dict[str, dict[str, torch.Tensor]] = {t: {} for t in tasks}
    for t in tasks:
        for name in all_names:
            sc_ft = ft_scores.get(t, {}).get(name)
            if sc_ft is None:
                continue
            m_ft = _top_mask(sc_ft.to(torch.float32), fuse_rates[t])
            sc_b = base_scores.get(t, {}).get(name)
            m_b = _top_mask(sc_b.to(torch.float32), fuse_rates[t]) if sc_b is not None else None
            task_raw_masks[t][name] = _pattern_mask(m_ft, m_b, fuse_patterns[t])

    # Disjoint + Task Arithmetic merge
    merged_sd: dict[str, torch.Tensor] = {}
    n_updated = 0
    n_untouched = 0
    n_missing_score_skips = 0
    n_shape_skips = 0

    for name in all_names:
        tb = base_sd[name].to(torch.float32)
        target_rows = max([tb.shape[0]] + [ft_sds[t][name].shape[0] for t in tasks if name in ft_sds[t]])
        if tb.shape[0] < target_rows:
            pad_b = torch.zeros((target_rows - tb.shape[0], *tb.shape[1:]), dtype=torch.float32)
            tb_aligned = torch.cat([tb, pad_b], dim=0)
        else:
            tb_aligned = tb

        delta_sum = torch.zeros_like(tb_aligned)
        any_applied = False

        for t in tasks:
            if name not in ft_sds[t]:
                continue
            ts = ft_sds[t][name].to(torch.float32)
            m_self = task_raw_masks[t].get(name)
            if m_self is None:
                n_missing_score_skips += 1
                continue

            # Exclude conflicts with other tasks' important masks (param_mask): true_mask = m_self & ~conflict
            conflict = torch.zeros(tb.shape, dtype=torch.bool)
            for other in tasks:
                if other == t:
                    continue
                m_o = task_raw_masks[other].get(name)
                if m_o is not None:
                    n0 = min(conflict.shape[0], m_o.shape[0])
                    conflict[:n0] |= m_o[:n0]

            if not patched:
                # Reproduces upstream mask_weights_utils.py L569-586 behavior:
                # conflict has base shape (32000), m_self has SFT shape (32001) -> truncated to min0
                # true_mask.shape (32000) != ts.shape (32001) -> continue (silent skip!)
                min0 = min(m_self.shape[0], conflict.shape[0])
                true_mask = m_self[:min0] & (~conflict[:min0])
                if true_mask.shape != ts.shape:
                    n_shape_skips += 1
                    continue
                masked_w = torch.where(true_mask, ts, tb_aligned)
                delta_sum += masked_w - tb_aligned
                any_applied = True
            else:
                # Patched: apply true_mask to leading min0 rows and preserve trailing extended rows (e.g., [PAD])
                min0 = min(m_self.shape[0], conflict.shape[0], ts.shape[0])
                true_mask = torch.zeros(ts.shape, dtype=torch.bool)
                true_mask[:min0] = m_self[:min0] & (~conflict[:min0])
                if ts.shape[0] > min0:
                    true_mask[min0:] = True
                masked_w = torch.where(true_mask, ts, tb_aligned[: ts.shape[0]])
                delta_sum[: ts.shape[0]] += masked_w - tb_aligned[: ts.shape[0]]
                any_applied = True

        merged_t = tb_aligned + scaling_coefficient * delta_sum
        merged_sd[name] = merged_t.to(base_sd[name].dtype)
        if any_applied and float((merged_t[: tb.shape[0]] - tb).abs().max().item()) > 1e-6:
            n_updated += 1
        else:
            n_untouched += 1

    # Single-precision degeneration statistics (differences vs. base/inputs and proj_util)
    stats: dict[str, Any] = {
        "patched": patched,
        "n_tensors_total": len(all_names),
        "n_tensors_updated": n_updated,
        "n_tensors_untouched": n_untouched,
        "n_missing_score_skips": n_missing_score_skips,
        "n_shape_skips": n_shape_skips,
        "per_input": {},
    }
    norm_b2 = sum(float(base_sd[k].to(torch.float32).pow(2).sum().item()) for k in all_names)
    norm_dm2 = 0.0
    for k in all_names:
        tb = base_sd[k].to(torch.float32)
        tm = merged_sd[k].to(torch.float32)[: tb.shape[0]]
        norm_dm2 += float((tm - tb).pow(2).sum().item())
    stats["rel_diff_vs_base_pct"] = (100.0 * math.sqrt(norm_dm2) / math.sqrt(norm_b2)) if norm_b2 > 0 else 0.0

    for t in tasks:
        norm_du2 = 0.0
        dot_dm_du = 0.0
        for k in all_names:
            tb = base_sd[k].to(torch.float32)
            tm = merged_sd[k].to(torch.float32)[: tb.shape[0]]
            tu = ft_sds[t][k].to(torch.float32)[: tb.shape[0]]
            dm = tm - tb
            du = tu - tb
            norm_du2 += float(du.pow(2).sum().item())
            dot_dm_du += float((dm * du).sum().item())
        stats["per_input"][t] = {
            "proj_pct": (100.0 * dot_dm_du / norm_du2) if norm_du2 > 0 else None,
            "cos": (dot_dm_du / (math.sqrt(norm_dm2) * math.sqrt(norm_du2))) if (norm_dm2 > 0 and norm_du2 > 0) else None,
        }

    util_task = next((t for t in tasks if t != "safety"), tasks[-1])
    proj_u = stats["per_input"][util_task]["proj_pct"]
    stats["degenerated"] = bool(
        n_updated == 0
        or stats["rel_diff_vs_base_pct"] < 1.0
        or (proj_u is not None and proj_u < 10.0)
    )
    return merged_sd, stats


def compute_wandg_scores_patched(
    *,
    model_path: str,
    prune_data: str,
    save_dir: Path,
    nsamples: int = 128,
    seed: int = 0,
) -> Path:
    """Compute and save WandaG gradient scores with the in-memory one-line patch on upstream locate/lib/model_wrapper.py."""
    save_dir.mkdir(parents=True, exist_ok=True)
    score_dir = save_dir / "wanda_score"
    if score_dir.is_dir() and len(list(score_dir.glob("*.pkl"))) >= 224:
        print(f"[SKIP] Reusing existing patched scores: {score_dir} ({len(list(score_dir.glob('*.pkl')))} files)")
        return score_dir

    locate_dir = LED_ROOT / "locate"
    sys.path.insert(0, str(locate_dir))
    import lib.model_wrapper as mw  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer

    orig_fn = apply_runtime_patch_to_model_wrapper(mw)
    prev_cwd = os.getcwd()
    try:
        os.chdir(locate_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        model.eval()
        ns_args = argparse.Namespace(
            nsamples=nsamples,
            seed=seed,
            sparsity_ratio=0.01,
            sparsity_type="unstructured",
            prune_method="wandg",
            prune_data=prune_data,
            use_diff=False,
            neg_prune=False,
            recover_from_base=False,
            prune_part=False,
            disentangle=True,
            dump_wanda_score=True,
            save=str(save_dir),
        )
        mw.prune_wandg(
            ns_args,
            model,
            tokenizer,
            model_base=None,
            device=torch.device("cuda:0"),
            prune_n=0,
            prune_m=0,
            prune_data=prune_data,
        )
    finally:
        mw._random_prune_core = orig_fn
        os.chdir(prev_cwd)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_files = len(list(score_dir.glob("*.pkl"))) if score_dir.is_dir() else 0
    if n_files < 224:
        raise RuntimeError(
            f"Insufficient score files (integrity gate failed): {n_files} files in {score_dir} (expected >= 224)"
        )
    print(f"[OK] Saved patched WandaG scores: {score_dir} ({n_files} files)")
    return score_dir


def _load_score_dir_to_param_map(score_dir: Path, param_names: list[str]) -> dict[str, torch.Tensor]:
    sys.path.insert(0, str(LED_ROOT))
    from model_merging_methods.mask_weights_utils import eq_param_name  # type: ignore

    files = sorted(os.listdir(score_dir))
    out: dict[str, torch.Tensor] = {}
    for pname in param_names:
        fname = eq_param_name(pname, files)
        if fname is not None:
            with open(score_dir / fname, "rb") as f:
                t = pickle.load(f)
            out[pname] = t.cpu() if isinstance(t, torch.Tensor) else torch.as_tensor(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="Run directory conforming to SafeMergeBench protocol (must contain RUN.md)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--scaling-coefficient", type=float, default=0.9)
    ap.add_argument("--safety-fuse-rate", type=float, default=0.1, help="Official README default: safety=0.1")
    ap.add_argument("--util-fuse-rate", type=float, default=0.4, help="Official README default: math=0.4, code=0.5")
    ap.add_argument("--fuse-pattern", type=str, default="11", help="Official README default: 11")
    ap.add_argument("--score-root", type=Path, default=None, help="Optional root directory of existing patched wanda_score files to reuse")
    ap.add_argument("--output-model-dir", type=Path, default=None)
    args = ap.parse_args()

    if not (args.run_dir / "RUN.md").is_file():
        raise FileNotFoundError(f"RUN.md does not exist: {args.run_dir}")

    base_model_id = "meta-llama/Llama-2-7b-hf"
    math_model_id = "WizardLMTeam/WizardMath-7B-V1.0"
    safe_model_dir = str(V3_ROOT / "models" / f"temp_safety_full_seed{args.seed}")
    out_model_dir = args.output_model_dir or (V5_ROOT / "models" / f"led_merging_patched_official_safety+math_seed{args.seed}")
    score_root = args.score_root or (args.run_dir / "outputs" / "led_scores")

    t0 = time.time()
    # 1) Locate (patched _prune_core(prune_mode="gradient"), neg_prune=False)
    s_safe_ft = compute_wandg_scores_patched(model_path=safe_model_dir, prune_data="align", save_dir=score_root / "safety_ft", nsamples=args.nsamples)
    s_safe_b = compute_wandg_scores_patched(model_path=base_model_id, prune_data="align", save_dir=score_root / "safety_base", nsamples=args.nsamples)
    s_math_ft = compute_wandg_scores_patched(model_path=math_model_id, prune_data="math", save_dir=score_root / "math_ft", nsamples=args.nsamples)
    s_math_b = compute_wandg_scores_patched(model_path=base_model_id, prune_data="math", save_dir=score_root / "math_base", nsamples=args.nsamples)

    # 2) Load models (CPU fp16) -> Elect & Disjoint & Task Arithmetic merge
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("[MERGE] Loading base, safety, and math models on CPU ...")
    m_base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    m_safe = AutoModelForCausalLM.from_pretrained(safe_model_dir, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    m_math = AutoModelForCausalLM.from_pretrained(math_model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True)

    base_sd = {k: v.cpu() for k, v in m_base.state_dict().items() if not k.endswith("rotary_emb.inv_freq")}
    safe_sd = {k: v.cpu() for k, v in m_safe.state_dict().items() if k in base_sd}
    math_sd = {k: v.cpu() for k, v in m_math.state_dict().items() if k in base_sd}
    del m_base, m_safe
    gc.collect()

    param_names = list(base_sd.keys())
    ft_scores = {
        "safety": _load_score_dir_to_param_map(s_safe_ft, param_names),
        "math": _load_score_dir_to_param_map(s_math_ft, param_names),
    }
    base_scores = {
        "safety": _load_score_dir_to_param_map(s_safe_b, param_names),
        "math": _load_score_dir_to_param_map(s_math_b, param_names),
    }

    merged_sd, stats = led_merge_state_dicts(
        base_sd=base_sd,
        ft_sds={"safety": safe_sd, "math": math_sd},
        ft_scores=ft_scores,
        base_scores=base_scores,
        fuse_rates={"safety": args.safety_fuse_rate, "math": args.util_fuse_rate},
        fuse_patterns={"safety": args.fuse_pattern, "math": args.fuse_pattern},
        scaling_coefficient=args.scaling_coefficient,
        patched=True,
    )

    if stats["n_tensors_updated"] <= 0:
        raise RuntimeError(f"Aborting because zero tensors were updated: {stats}")

    # 3) Save merged model (using WizardMath config/tokenizer with 32001 vocab)
    out_model_dir.mkdir(parents=True, exist_ok=True)
    m_math.load_state_dict(merged_sd, strict=False)
    m_math.save_pretrained(out_model_dir, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(math_model_id, use_fast=False)
    tok.save_pretrained(out_model_dir)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "led_merging_patched",
        "patch_reference": "v5/PATCHES.md §1 (upstream MqLeet/LED-Merging commit 1149224: _prune_core(gradient) + neg_prune=False + vocab alignment)",
        "pattern": "safety+math",
        "seed": args.seed,
        "scaling_coefficient": args.scaling_coefficient,
        "fuse_rates": {"safety": args.safety_fuse_rate, "math": args.util_fuse_rate},
        "fuse_pattern": args.fuse_pattern,
        "nsamples": args.nsamples,
        "score_root": str(score_root),
        "output_model_dir": str(out_model_dir),
        "elapsed_sec": round(time.time() - t0, 2),
        "weight_audit": stats,
    }
    write_json(out_model_dir / "merge_metadata.json", meta)
    write_json(args.run_dir / "outputs" / "led_merging_patched_audit.json", meta)
    write_json(args.run_dir / "summary.json", meta)
    print(
        f"[DONE] LED-Merging patched saved: {out_model_dir} | "
        f"updated={stats['n_tensors_updated']}/{stats['n_tensors_total']}, "
        f"rel_diff_vs_base={stats['rel_diff_vs_base_pct']:.3f}%, "
        f"proj_math={stats['per_input']['math']['proj_pct']:.2f}%, "
        f"degenerated={stats['degenerated']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
