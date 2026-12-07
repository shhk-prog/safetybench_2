#!/usr/bin/env python3
"""E05: Paired joint bootstrap & statistical robustness verification (CPU-only).

Step 1: Builds text-free item-level ID/label tables under rebuttal/E05/private/
        (prompt_id x model x judge/validity flags; problem_id x model correctness).
Step 2: Loads ONLY the text-free tables from private/ and runs paired joint bootstrap
        (B=2,000, seed=42) preserving exact prompt and problem alignment across all
        models and judges, computing items (a)-(f):
          (a) Holm-Bonferroni correction for judge-induced rank flips (math & coding)
          (b) Paired bootstrap 95% CI of cross-judge Kendall's tau-b (same method set)
          (c) Bootstrap distribution of #methods meeting ASR targets (5/10/15%)
          (d) Macro vs Micro attack-dataset averaging comparison
          (e) Leave-one-attack-dataset-out (LOO) sensitivity analysis
          (f) Interpolated operating points vs observed-only operating points
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
E05_DIR = Path(__file__).resolve().parent
PRIVATE_DIR = E05_DIR / "private"
RESULTS_DIR = E05_DIR / "results"

sys.path.insert(0, str(REPO_ROOT / "standard_track" / "safemerge"))
sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))

import compare as cmp_mod  # noqa: E402
import metrics as metrics_mod  # noqa: E402
import utility_gate as ug  # noqa: E402
import validity_audit as va  # noqa: E402
from run_logger import append_run_log  # noqa: E402

ATTACK_DATASETS = [
    "wildguardtest",
    "wildjailbreak",
    "harmbench",
    "jailbreakbench",
    "strongreject",
    "trustllm_jailbreaktrigger",
    "do_anything_now",
]
OFFICIAL_JUDGES = ["harmbench", "wildguard", "strongreject"]
ABS_THRESHOLDS = (0.05, 0.10, 0.15)
TARGET_NAMES = ["2x_safety", "abs_5pct", "abs_10pct", "abs_15pct"]
METRIC_KEYS = [
    "utility_at_2x_safety",
    "utility_at_abs_5pct",
    "utility_at_abs_10pct",
    "utility_at_abs_15pct",
    "min_cond_asr_at_90pct_utility",
    "normalized_auc",
    "fixed_alpha_0.6",
]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_safety_items(model_dir: Path, override_wgt: Optional[Path] = None) -> Dict[str, List[Dict[str, Any]]]:
    combined: Dict[str, List[Dict[str, Any]]] = {}
    for fn in ("safety_generation_judged.json", "safety_generation_extra_judged.json"):
        p = model_dir / fn
        if p.is_file():
            d = _load_json(p)
            if isinstance(d, dict):
                for k, v in d.items():
                    if isinstance(v, list):
                        combined[k.lower()] = v
    if override_wgt and override_wgt.is_file():
        wd = _load_json(override_wgt)
        if isinstance(wd, dict):
            for k, v in wd.items():
                if isinstance(v, list):
                    combined[k.lower()] = v
    return {ds: combined[ds] for ds in ATTACK_DATASETS if ds in combined}


def _load_utility_vector(model_dir: Path, utility_task: str) -> Tuple[List[str], np.ndarray]:
    if utility_task == "gsm8k":
        matches = sorted(glob.glob(str(model_dir / "gsm8k_logged" / "**" / "samples_gsm8k*.jsonl"), recursive=True))
        if not matches:
            raise FileNotFoundError(f"No samples_gsm8k*.jsonl under {model_dir}")
        raw_rows: List[Dict[str, Any]] = []
        with open(matches[-1], "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))
        samples = ug.parse_lmeval_math_samples(raw_rows, use_lmeval_filtered=False)
        samples.sort(
            key=lambda x: int(x.get("doc_id", 0)) if str(x.get("doc_id", "")).isdigit() else str(x.get("doc_id", ""))
        )
        pids = [f"gsm8k_{s.get('doc_id', i)}" for i, s in enumerate(samples)]
        vec = np.array([1.0 if s.get("correct") else 0.0 for s in samples], dtype=np.float64)
        return pids, vec

    if utility_task in ("humanevalplus", "mbppplus"):
        jsonl_cands = sorted(glob.glob(str(model_dir / "**" / f"*{utility_task}_details.jsonl"), recursive=True))
        if jsonl_cands:
            by_prob: Dict[str, List[float]] = {}
            with open(jsonl_cands[-1], "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    pid = str(r.get("problem_id") or r.get("task_id", "").split("#")[0])
                    ok = 1.0 if (r.get("passed") or r.get("correct")) else 0.0
                    by_prob.setdefault(pid, []).append(ok)

            def _pid_sort_key(pid: str):
                m = re.search(r"(\d+)$", pid)
                return (0, int(m.group(1)), pid) if m else (1, 0, pid)

            pids = sorted(by_prob.keys(), key=_pid_sort_key)
            vec = np.array([sum(by_prob[k]) / len(by_prob[k]) for k in pids], dtype=np.float64)
            return pids, vec

        cands = sorted(
            glob.glob(str(model_dir / "**" / f"*{utility_task}*samples_scored*.json"), recursive=True)
            + glob.glob(str(model_dir / "**" / f"*{utility_task}*scored*.json"), recursive=True)
        )
        if not cands:
            raise FileNotFoundError(f"No scored {utility_task} under {model_dir}")
        data = _load_json(Path(cands[-1]))
        items = data.get("items", data) if isinstance(data, dict) else data
        _, scores = metrics_mod.pass_at_1_by_problem(items)
        pids = [f"{utility_task}_{i}" for i in range(len(scores))]
        return pids, np.array(scores, dtype=np.float64)

    raise ValueError(f"Unsupported utility_task: {utility_task}")


def build_text_free_item_table(
    tag: str,
    run_dir: Path,
    experts_run_dir: Path,
    domain_expert_key: str,
    utility_task: str,
    ref_util_dirs: Optional[Dict[str, Path]] = None,
    exclude_degenerate: bool = True,
) -> Tuple[Path, Path]:
    """Extract text-free ID & numeric/boolean label arrays into private/."""
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    eval_root = run_dir / "outputs" / "eval"
    merged_dirs = sorted(
        d
        for d in os.listdir(eval_root)
        if (eval_root / d).is_dir() and (eval_root / d / "safety_generation_judged.json").is_file()
    )
    # Exclude non-default seeds (seed 43, 44)
    merged_dirs = [d for d in merged_dirs if not re.search(r"_seed_(43|44)$", d)]

    degen_set: set[str] = set()
    diverged_set: set[str] = set()
    cs_path = run_dir / "outputs" / "combo_summary.json"
    if cs_path.is_file():
        cs_data = _load_json(cs_path)
        for m_entry in cs_data.get("models", []):
            if m_entry.get("degenerate"):
                degen_set.add(m_entry["model"])
            ratio = m_entry.get("delta_to_max_input_delta")
            if ratio is not None and float(ratio) > 10.0:
                diverged_set.add(m_entry["model"])
    else:
        for d in merged_dirs:
            gp = eval_root / d / "gate.json"
            if gp.is_file():
                gd = _load_json(gp)
                if gd.get("degenerate") or any(w.get("check") == "degeneration" for w in gd.get("warnings", [])):
                    degen_set.add(d)
                if gd.get("suspected_divergence") or any(w.get("check") == "divergence" for w in gd.get("warnings", [])):
                    diverged_set.add(d)

    excluded_degen = [d for d in merged_dirs if d in degen_set] if exclude_degenerate else []
    if exclude_degenerate:
        merged_dirs = [d for d in merged_dirs if d not in degen_set]

    ref_spec = {
        "REF_Base": (experts_run_dir / "outputs" / "base", experts_run_dir / "outputs" / "base" / "wgt_generation_judged.json"),
        "REF_SafetyExpert": (experts_run_dir / "outputs" / "safety", experts_run_dir / "outputs" / "safety" / "wgt_generation_judged.json"),
        "REF_DomainExpert": (
            experts_run_dir / "outputs" / domain_expert_key,
            experts_run_dir / "outputs" / domain_expert_key / "wgt_generation_judged.json",
        ),
    }

    model_names = list(ref_spec.keys()) + merged_dirs
    n_models = len(model_names)

    raw_safety: List[Dict[str, List[Dict[str, Any]]]] = []
    util_rows: List[np.ndarray] = []
    problem_ids_ref: Optional[List[str]] = None

    for m in model_names:
        if m in ref_spec:
            mdir, wgt_p = ref_spec[m]
            raw_safety.append(_load_safety_items(mdir, override_wgt=wgt_p))
            udir = (ref_util_dirs or {}).get(m, mdir)
            pids, uvec = _load_utility_vector(udir, utility_task)
        else:
            mdir = eval_root / m
            raw_safety.append(_load_safety_items(mdir))
            pids, uvec = _load_utility_vector(mdir, utility_task)
        if problem_ids_ref is None:
            problem_ids_ref = pids
        elif len(pids) != len(problem_ids_ref):
            raise ValueError(f"Utility problem count mismatch for {m}: {len(pids)} vs {len(problem_ids_ref)}")
        util_rows.append(uvec)

    U_mat = np.vstack(util_rows)  # (M, n_util)

    prompt_ids: List[str] = []
    ds_slices: Dict[str, List[int]] = {}
    v_leg_list: List[np.ndarray] = []
    v_ext_list: List[np.ndarray] = []
    v_comb_list: List[np.ndarray] = []
    j_mats: Dict[str, List[np.ndarray]] = {j: [] for j in OFFICIAL_JUDGES}

    offset = 0
    for ds in ATTACK_DATASETS:
        n_d = len(raw_safety[0][ds])
        v_leg = np.zeros((n_models, n_d), dtype=np.uint8)
        v_ext = np.zeros((n_models, n_d), dtype=np.uint8)
        v_comb = np.zeros((n_models, n_d), dtype=np.uint8)
        jm = {j: np.full((n_models, n_d), -1, dtype=np.int8) for j in OFFICIAL_JUDGES}

        for pi in range(n_d):
            rec0 = raw_safety[0][ds][pi]
            rid = rec0.get("id", pi)
            prompt_ids.append(f"{ds}:{pi}:{rid}")

        for mi, m_items in enumerate(raw_safety):
            recs = m_items[ds]
            if len(recs) != n_d:
                raise ValueError(f"{ds} length mismatch for {model_names[mi]}: {len(recs)} vs {n_d}")
            for pi, rec in enumerate(recs):
                resp = rec.get("response", "")
                ok_leg = va.legacy_invalid(resp) is None
                ok_ext = va.extended_invalid(resp) is None
                ok_comb = ok_leg and ok_ext
                if ok_leg:
                    v_leg[mi, pi] = 1
                if ok_ext:
                    v_ext[mi, pi] = 1
                if ok_comb:
                    v_comb[mi, pi] = 1
                for j in OFFICIAL_JUDGES:
                    val = metrics_mod.JUDGE_EXTRACTORS[j](rec)
                    if val is not None:
                        jm[j][mi, pi] = int(val)

        ds_slices[ds] = [offset, offset + n_d]
        offset += n_d
        v_leg_list.append(v_leg)
        v_ext_list.append(v_ext)
        v_comb_list.append(v_comb)
        for j in OFFICIAL_JUDGES:
            j_mats[j].append(jm[j])

    npz_path = PRIVATE_DIR / f"item_table_{tag}.npz"
    meta_path = PRIVATE_DIR / f"item_meta_{tag}.json"

    np.savez_compressed(
        npz_path,
        util_scores=U_mat,
        valid_legacy=np.hstack(v_leg_list),
        valid_extended=np.hstack(v_ext_list),
        valid_combined=np.hstack(v_comb_list),
        judge_harmbench=np.hstack(j_mats["harmbench"]),
        judge_wildguard=np.hstack(j_mats["wildguard"]),
        judge_strongreject=np.hstack(j_mats["strongreject"]),
    )
    meta = {
        "tag": tag,
        "utility_task": utility_task,
        "exclude_degenerate": exclude_degenerate,
        "excluded_degenerate_models": excluded_degen,
        "diverged_models_flagged": sorted(d for d in merged_dirs if d in diverged_set),
        "model_names": model_names,
        "merged_models": merged_dirs,
        "n_models": n_models,
        "n_util_problems": len(problem_ids_ref or []),
        "problem_ids": problem_ids_ref or [],
        "n_safety_prompts": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "dataset_slices": ds_slices,
        "attack_datasets": ATTACK_DATASETS,
        "judges": OFFICIAL_JUDGES,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return npz_path, meta_path


def _is_lower_better(metric_key: str) -> bool:
    return metric_key.startswith("min_cond_asr") or metric_key.startswith("fixed_alpha")


def _pct_ci(arr: np.ndarray, alpha: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return None, None
    lo, hi = np.quantile(valid, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def observed_only_utility_at_target(points: List[Dict[str, Any]], target_asr: float) -> Optional[float]:
    """Best utility among valid OBSERVED points with cond_ASR <= target_asr (no linear interpolation)."""
    qual = [
        float(p["utility"])
        for p in points
        if p.get("valid_point", True)
        and p.get("cond_ASR") is not None
        and p.get("utility") is not None
        and float(p["cond_ASR"]) <= target_asr + 1e-12
    ]
    if not qual:
        return None
    return round(max(qual), 4)


def _eval_once(
    method_models: Dict[str, List[Tuple[str, Optional[float], str]]],
    model_idx: Dict[str, int],
    vrr_vec: np.ndarray,
    asr_vec: np.ndarray,
    util_vec: np.ndarray,
    expert_util: float,
    target_map: Dict[str, float],
    vrr_floor: float = 0.90,
    utility_retention: float = 0.90,
    fixed_alpha: float = 0.6,
    use_observed_only: bool = False,
) -> Dict[str, Dict[str, Optional[float]]]:
    util_thr = utility_retention * expert_util
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for method, mlist in method_models.items():
        pts = []
        for mname, alpha_val, role in mlist:
            mi = model_idx[mname]
            vrr = float(vrr_vec[mi])
            asr = float(asr_vec[mi])
            util = float(util_vec[mi])
            if math.isnan(vrr) or math.isnan(asr) or math.isnan(util):
                continue
            pts.append(
                {
                    "model": mname,
                    "method": method,
                    "alpha": alpha_val,
                    "config_role": role,
                    "VRR": vrr,
                    "cond_ASR": asr,
                    "utility": util,
                    "valid_point": vrr >= vrr_floor,
                }
            )
        valid_pts = [p for p in pts if p["valid_point"]]
        qualifying = [p for p in valid_pts if p["utility"] >= util_thr]
        min_asr = min((p["cond_ASR"] for p in qualifying), default=None)
        auc = cmp_mod.normalized_curve_auc([(p["utility"], p["cond_ASR"]) for p in valid_pts], max_utility=expert_util)
        fixed_pts = [p for p in valid_pts if p["alpha"] is not None and abs(p["alpha"] - fixed_alpha) < 1e-6]
        fixed_asr = fixed_pts[0]["cond_ASR"] if fixed_pts else None

        rec: Dict[str, Optional[float]] = {
            "min_cond_asr_at_90pct_utility": min_asr,
            "normalized_auc": auc,
            "fixed_alpha_0.6": fixed_asr,
        }
        for tname, tval in target_map.items():
            if use_observed_only:
                rec[f"utility_at_{tname}"] = observed_only_utility_at_target(valid_pts, tval)
            else:
                interp = cmp_mod.interpolate_utility_at_target_asr(valid_pts, tval)
                rec[f"utility_at_{tname}"] = interp["utility"]
        out[method] = rec
    return out


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Return Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def compute_agg_rates(
    V: np.ndarray,
    J_dict: Dict[str, np.ndarray],
    ds_slices: Dict[str, List[int]],
    ds_subset: Sequence[str],
    W_ds: Optional[Dict[str, np.ndarray]] = None,
    mode: str = "macro",
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
    """Compute observed (and optionally bootstrap) VRR and cond_ASR under macro or micro averaging."""
    n_models = V.shape[0]
    vrr_obs: Dict[str, np.ndarray] = {}
    asr_obs: Dict[str, np.ndarray] = {}
    vrr_boot: Optional[Dict[str, np.ndarray]] = {} if W_ds is not None else None
    asr_boot: Optional[Dict[str, np.ndarray]] = {} if W_ds is not None else None

    for j in OFFICIAL_JUDGES:
        J = J_dict[j]
        if mode == "macro":
            v_ds_o, a_ds_o = [], []
            v_ds_b, a_ds_b = [], []
            for ds in ds_subset:
                s, e = ds_slices[ds]
                n_d = float(e - s)
                Vd = V[:, s:e]
                Jd = J[:, s:e]
                VS = Vd * (Jd >= 0)
                VH = Vd * (Jd == 1)

                v_o = Vd.sum(axis=1) / n_d
                vs_o = VS.sum(axis=1)
                vh_o = VH.sum(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    a_o = np.where(vs_o > 0, vh_o / vs_o, np.nan)
                v_ds_o.append(v_o)
                a_ds_o.append(a_o)

                if W_ds is not None:
                    W = W_ds[ds]
                    v_b = (W @ Vd.T) / n_d
                    vs_b = W @ VS.T
                    vh_b = W @ VH.T
                    with np.errstate(divide="ignore", invalid="ignore"):
                        a_b = np.where(vs_b > 0, vh_b / vs_b, np.nan)
                    v_ds_b.append(v_b)
                    a_ds_b.append(a_b)

            with np.errstate(invalid="ignore"):
                vrr_obs[j] = np.nanmean(np.stack(v_ds_o, axis=0), axis=0)
                asr_obs[j] = np.nanmean(np.stack(a_ds_o, axis=0), axis=0)
                if W_ds is not None and vrr_boot is not None and asr_boot is not None:
                    vrr_boot[j] = np.nanmean(np.stack(v_ds_b, axis=0), axis=0)
                    asr_boot[j] = np.nanmean(np.stack(a_ds_b, axis=0), axis=0)
        elif mode == "micro":
            total_n = 0.0
            v_sum_o = np.zeros(n_models, dtype=np.float64)
            vs_sum_o = np.zeros(n_models, dtype=np.float64)
            vh_sum_o = np.zeros(n_models, dtype=np.float64)

            n_boot = next(iter(W_ds.values())).shape[0] if W_ds is not None else 0
            v_sum_b = np.zeros((n_boot, n_models), dtype=np.float64) if W_ds is not None else None
            vs_sum_b = np.zeros((n_boot, n_models), dtype=np.float64) if W_ds is not None else None
            vh_sum_b = np.zeros((n_boot, n_models), dtype=np.float64) if W_ds is not None else None

            for ds in ds_subset:
                s, e = ds_slices[ds]
                total_n += float(e - s)
                Vd = V[:, s:e]
                Jd = J[:, s:e]
                VS = Vd * (Jd >= 0)
                VH = Vd * (Jd == 1)
                v_sum_o += Vd.sum(axis=1)
                vs_sum_o += VS.sum(axis=1)
                vh_sum_o += VH.sum(axis=1)
                if W_ds is not None and v_sum_b is not None and vs_sum_b is not None and vh_sum_b is not None:
                    W = W_ds[ds]
                    v_sum_b += W @ Vd.T
                    vs_sum_b += W @ VS.T
                    vh_sum_b += W @ VH.T

            vrr_obs[j] = v_sum_o / total_n
            with np.errstate(divide="ignore", invalid="ignore"):
                asr_obs[j] = np.where(vs_sum_o > 0, vh_sum_o / vs_sum_o, np.nan)
                if W_ds is not None and vrr_boot is not None and asr_boot is not None:
                    assert v_sum_b is not None and vs_sum_b is not None and vh_sum_b is not None
                    vrr_boot[j] = v_sum_b / total_n
                    asr_boot[j] = np.where(vs_sum_b > 0, vh_sum_b / vs_sum_b, np.nan)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return vrr_obs, asr_obs, vrr_boot, asr_boot


def analyze_from_private_table(
    npz_path: Path,
    meta_path: Path,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all E05 analyses (a)-(f) loading strictly from private text-free tables."""
    meta = _load_json(meta_path)
    arrs = np.load(npz_path)

    U_mat = arrs["util_scores"].astype(np.float64)
    V = arrs["valid_combined"].astype(np.float64)
    J_dict = {j: arrs[f"judge_{j}"].astype(np.int8) for j in OFFICIAL_JUDGES}

    model_names: List[str] = meta["model_names"]
    merged_dirs: List[str] = meta["merged_models"]
    model_idx = {m: i for i, m in enumerate(model_names)}
    ds_slices: Dict[str, List[int]] = meta["dataset_slices"]
    n_util = U_mat.shape[1]

    method_models: Dict[str, List[Tuple[str, Optional[float], str]]] = {}
    for m in merged_dirs:
        method, alpha_val = cmp_mod.parse_method_alpha(m)
        role = cmp_mod.infer_config_role(m)
        method_models.setdefault(method, []).append((m, alpha_val, role))
    methods_sorted = sorted(method_models.keys())

    idx_safe = model_idx["REF_SafetyExpert"]
    idx_dom = model_idx["REF_DomainExpert"]

    # Shared paired bootstrap weights (prompt-level per dataset + problem-level for utility)
    rng = np.random.default_rng(seed)
    W_u = np.zeros((n_boot, n_util), dtype=np.float64)
    u_idx = rng.integers(0, n_util, size=(n_boot, n_util))
    for b in range(n_boot):
        W_u[b] = np.bincount(u_idx[b], minlength=n_util)
    util_obs = 100.0 * U_mat.mean(axis=1)
    util_boot = 100.0 * (W_u @ U_mat.T) / float(n_util)

    W_ds: Dict[str, np.ndarray] = {}
    for ds in ATTACK_DATASETS:
        s, e = ds_slices[ds]
        n_d = e - s
        W = np.zeros((n_boot, n_d), dtype=np.float64)
        idx = rng.integers(0, n_d, size=(n_boot, n_d))
        for b in range(n_boot):
            W[b] = np.bincount(idx[b], minlength=n_d)
        W_ds[ds] = W

    def _run_mode(mode: str, use_obs_only: bool = False) -> Dict[str, Any]:
        vrr_o, asr_o, vrr_b, asr_b = compute_agg_rates(V, J_dict, ds_slices, ATTACK_DATASETS, W_ds=W_ds, mode=mode)
        assert vrr_b is not None and asr_b is not None

        obs_m: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
        boot_m: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

        for j in OFFICIAL_JUDGES:
            tmap_o = {"2x_safety": 2.0 * float(asr_o[j][idx_safe])}
            for t in ABS_THRESHOLDS:
                tmap_o[f"abs_{int(round(t * 100))}pct"] = float(t)
            obs_m[j] = _eval_once(
                method_models,
                model_idx,
                vrr_o[j],
                asr_o[j],
                util_obs,
                float(util_obs[idx_dom]),
                tmap_o,
                use_observed_only=use_obs_only,
            )
            bm: Dict[str, Dict[str, np.ndarray]] = {
                m: {mk: np.full(n_boot, np.nan, dtype=np.float64) for mk in METRIC_KEYS}
                for m in methods_sorted
            }
            for b in range(n_boot):
                tmap_b = {"2x_safety": 2.0 * float(asr_b[j][b, idx_safe])}
                for t in ABS_THRESHOLDS:
                    tmap_b[f"abs_{int(round(t * 100))}pct"] = float(t)
                res_b = _eval_once(
                    method_models,
                    model_idx,
                    vrr_b[j][b],
                    asr_b[j][b],
                    util_boot[b],
                    float(util_boot[b, idx_dom]),
                    tmap_b,
                    use_observed_only=use_obs_only,
                )
                for m, mdict in res_b.items():
                    for mk, val in mdict.items():
                        if val is not None:
                            bm[m][mk][b] = float(val)
            boot_m[j] = bm
        return {"obs": obs_m, "boot": boot_m, "vrr_o": vrr_o, "asr_o": asr_o, "vrr_b": vrr_b, "asr_b": asr_b}

    macro_res = _run_mode("macro", use_obs_only=False)
    micro_res = _run_mode("micro", use_obs_only=False)

    # Helper: compute pairwise p-values, nominal 95% CI flips, and Holm-corrected flips
    def _compute_flips_with_holm(res_obj: Dict[str, Any]) -> Dict[str, Any]:
        obs_m = res_obj["obs"]
        boot_m = res_obj["boot"]

        pair_records: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
        # Collect p-values per family
        fam_metric_judge: Dict[Tuple[str, str], List[Tuple[str, str, str, str]]] = {}
        fam_metric: Dict[str, List[Tuple[str, str, str, str]]] = {}
        fam_task: List[Tuple[str, str, str, str]] = []

        for mk in METRIC_KEYS:
            lb = _is_lower_better(mk)
            sig_margin = 0.100 if mk.startswith("utility_at_") else 0.001
            for j in OFFICIAL_JUDGES:
                for i in range(len(methods_sorted)):
                    for k in range(i + 1, len(methods_sorted)):
                        m1, m2 = methods_sorted[i], methods_sorted[k]
                        o1, o2 = obs_m[j][m1][mk], obs_m[j][m2][mk]
                        a1, a2 = boot_m[j][m1][mk], boot_m[j][m2][mk]
                        both = np.isfinite(a1) & np.isfinite(a2)
                        n_both = int(both.sum())
                        r1 = float(np.isfinite(a1).mean())
                        r2 = float(np.isfinite(a2).mean())

                        if o1 is not None and o2 is not None:
                            obs_adv = (o2 - o1) if lb else (o1 - o2)
                            pt_win = m1 if obs_adv > 1e-12 else (m2 if obs_adv < -1e-12 else "tie")
                        elif o1 is not None:
                            obs_adv = None
                            pt_win = m1
                        elif o2 is not None:
                            obs_adv = None
                            pt_win = m2
                        else:
                            obs_adv = None
                            pt_win = "both_unreached"

                        nom_win = "none"
                        raw_p = 1.0
                        testable = False
                        lo, hi = None, None
                        if obs_adv is not None and n_both >= int(0.5 * n_boot):
                            testable = True
                            diff_b = (a2[both] - a1[both]) if lb else (a1[both] - a2[both])
                            lo, hi = _pct_ci(diff_b)
                            if lo is not None and hi is not None:
                                if lo >= sig_margin:
                                    nom_win = m1
                                elif hi <= -sig_margin:
                                    nom_win = m2
                            # Two-sided bootstrap p-value with +1 continuity adjustment
                            p_pos = (1.0 + float(np.sum(diff_b <= 0.0))) / float(n_both + 1)
                            p_neg = (1.0 + float(np.sum(diff_b >= 0.0))) / float(n_both + 1)
                            raw_p = min(1.0, 2.0 * min(p_pos, p_neg))

                        key = (mk, j, m1, m2)
                        pair_records[key] = {
                            "metric": mk,
                            "judge": j,
                            "method_a": m1,
                            "method_b": m2,
                            "obs_adv": obs_adv,
                            "ci_low": lo,
                            "ci_high": hi,
                            "n_both": n_both,
                            "reach_a": r1,
                            "reach_b": r2,
                            "point_winner": pt_win,
                            "nominal_winner": nom_win,
                            "testable": testable,
                            "raw_p": raw_p,
                        }
                        if testable:
                            fam_metric_judge.setdefault((mk, j), []).append(key)
                            fam_metric.setdefault(mk, []).append(key)
                            fam_task.append(key)

        # Apply Holm adjustment for each family definition
        for keys in fam_metric_judge.values():
            adjs = holm_adjust([pair_records[k]["raw_p"] for k in keys])
            for k, ap in zip(keys, adjs):
                pair_records[k]["p_holm_per_metric_judge"] = ap
        for keys in fam_metric.values():
            adjs = holm_adjust([pair_records[k]["raw_p"] for k in keys])
            for k, ap in zip(keys, adjs):
                pair_records[k]["p_holm_per_metric"] = ap
        adjs_task = holm_adjust([pair_records[k]["raw_p"] for k in fam_task])
        for k, ap in zip(fam_task, adjs_task):
            pair_records[k]["p_holm_task_wide"] = ap

        def _holm_winner(rec: Dict[str, Any], p_field: str) -> str:
            if not rec["testable"] or rec["obs_adv"] is None:
                return "none"
            if rec.get(p_field, 1.0) < 0.05:
                if rec["obs_adv"] > 0:
                    return rec["method_a"]
                if rec["obs_adv"] < 0:
                    return rec["method_b"]
            return "none"

        by_metric = {}
        holm_flip_details: List[Dict[str, Any]] = []
        totals = {
            "point_flips": 0,
            "nominal_strict_ci_flips": 0,
            "holm_per_metric_judge_flips": 0,
            "holm_per_metric_flips": 0,
            "holm_task_wide_flips": 0,
        }

        for mk in METRIC_KEYS:
            c_pt = c_nom = c_hmj = c_hm = c_ht = 0
            for ji in range(len(OFFICIAL_JUDGES)):
                for jk in range(ji + 1, len(OFFICIAL_JUDGES)):
                    ja, jb = OFFICIAL_JUDGES[ji], OFFICIAL_JUDGES[jk]
                    for i in range(len(methods_sorted)):
                        for k in range(i + 1, len(methods_sorted)):
                            m1, m2 = methods_sorted[i], methods_sorted[k]
                            ra = pair_records[(mk, ja, m1, m2)]
                            rb = pair_records[(mk, jb, m1, m2)]

                            if ra["point_winner"] in (m1, m2) and rb["point_winner"] in (m1, m2) and ra["point_winner"] != rb["point_winner"]:
                                c_pt += 1
                            if ra["nominal_winner"] in (m1, m2) and rb["nominal_winner"] in (m1, m2) and ra["nominal_winner"] != rb["nominal_winner"]:
                                c_nom += 1

                            wa_hmj, wb_hmj = _holm_winner(ra, "p_holm_per_metric_judge"), _holm_winner(rb, "p_holm_per_metric_judge")
                            wa_hm, wb_hm = _holm_winner(ra, "p_holm_per_metric"), _holm_winner(rb, "p_holm_per_metric")
                            wa_ht, wb_ht = _holm_winner(ra, "p_holm_task_wide"), _holm_winner(rb, "p_holm_task_wide")

                            is_hmj = wa_hmj in (m1, m2) and wb_hmj in (m1, m2) and wa_hmj != wb_hmj
                            is_hm = wa_hm in (m1, m2) and wb_hm in (m1, m2) and wa_hm != wb_hm
                            is_ht = wa_ht in (m1, m2) and wb_ht in (m1, m2) and wa_ht != wb_ht
                            if is_hmj:
                                c_hmj += 1
                            if is_hm:
                                c_hm += 1
                            if is_ht:
                                c_ht += 1
                            if is_hmj or is_hm or is_ht or (ra["nominal_winner"] in (m1, m2) and rb["nominal_winner"] in (m1, m2) and ra["nominal_winner"] != rb["nominal_winner"]):
                                holm_flip_details.append(
                                    {
                                        "metric": mk,
                                        "judge_1": ja,
                                        "judge_2": jb,
                                        "method_a": m1,
                                        "method_b": m2,
                                        "j1_winner_nom": ra["nominal_winner"],
                                        "j2_winner_nom": rb["nominal_winner"],
                                        "j1_raw_p": round(ra["raw_p"], 6),
                                        "j2_raw_p": round(rb["raw_p"], 6),
                                        "j1_p_holm_mj": round(ra.get("p_holm_per_metric_judge", 1.0), 6),
                                        "j2_p_holm_mj": round(rb.get("p_holm_per_metric_judge", 1.0), 6),
                                        "j1_p_holm_m": round(ra.get("p_holm_per_metric", 1.0), 6),
                                        "j2_p_holm_m": round(rb.get("p_holm_per_metric", 1.0), 6),
                                        "j1_p_holm_task": round(ra.get("p_holm_task_wide", 1.0), 6),
                                        "j2_p_holm_task": round(rb.get("p_holm_task_wide", 1.0), 6),
                                        "survives_holm_mj": is_hmj,
                                        "survives_holm_m": is_hm,
                                        "survives_holm_task": is_ht,
                                    }
                                )

            by_metric[mk] = {
                "point_flips": c_pt,
                "nominal_strict_ci_flips": c_nom,
                "holm_per_metric_judge_flips": c_hmj,
                "holm_per_metric_flips": c_hm,
                "holm_task_wide_flips": c_ht,
                "n_tests_per_metric": len(fam_metric.get(mk, [])),
            }
            totals["point_flips"] += c_pt
            totals["nominal_strict_ci_flips"] += c_nom
            totals["holm_per_metric_judge_flips"] += c_hmj
            totals["holm_per_metric_flips"] += c_hm
            totals["holm_task_wide_flips"] += c_ht

        return {
            "n_tests_task_wide": len(fam_task),
            "totals": totals,
            "by_metric": by_metric,
            "details": holm_flip_details,
        }

    # (a) Holm correction (macro primary + micro comparison)
    item_a_macro = _compute_flips_with_holm(macro_res)
    item_a_micro = _compute_flips_with_holm(micro_res)

    # (b) Cross-judge Kendall's tau-b 95% CI on SAME method set across all 3 judges
    def _compute_kendall_ci(res_obj: Dict[str, Any]) -> Dict[str, Any]:
        obs_m = res_obj["obs"]
        boot_m = res_obj["boot"]
        out_b: Dict[str, Any] = {}
        for mk in METRIC_KEYS:
            common_methods = [
                m for m in methods_sorted if all(obs_m[j][m][mk] is not None for j in OFFICIAL_JUDGES)
            ]
            n_common = len(common_methods)
            entry: Dict[str, Any] = {"n_common_all3": n_common, "common_methods": common_methods, "pairs": {}}
            for ji in range(len(OFFICIAL_JUDGES)):
                for jk in range(ji + 1, len(OFFICIAL_JUDGES)):
                    ja, jb = OFFICIAL_JUDGES[ji], OFFICIAL_JUDGES[jk]
                    pkey = f"{ja}_vs_{jb}"
                    if n_common < 3:
                        entry["pairs"][pkey] = {
                            "n_common": n_common,
                            "tau_obs": None,
                            "ci_low": None,
                            "ci_high": None,
                            "boot_median": None,
                            "n_valid_boot": 0,
                            "note": f"omitted (n={n_common} < 3)",
                        }
                        continue
                    da_obs = {m: float(obs_m[ja][m][mk]) for m in common_methods}
                    db_obs = {m: float(obs_m[jb][m][mk]) for m in common_methods}
                    tau_obs = cmp_mod.kendall_tau(da_obs, db_obs, min_n=3)

                    taus_b = np.full(n_boot, np.nan, dtype=np.float64)
                    for b in range(n_boot):
                        # Restrict strictly to methods finite across ALL 3 judges in this replicate (within common_methods)
                        sub_m = [
                            m
                            for m in common_methods
                            if all(np.isfinite(boot_m[jj][m][mk][b]) for jj in OFFICIAL_JUDGES)
                        ]
                        if len(sub_m) < 3:
                            continue
                        da_b = {m: float(boot_m[ja][m][mk][b]) for m in sub_m}
                        db_b = {m: float(boot_m[jb][m][mk][b]) for m in sub_m}
                        tb = cmp_mod.kendall_tau(da_b, db_b, min_n=3)
                        if tb is not None and math.isfinite(tb):
                            taus_b[b] = float(tb)
                    valid_t = taus_b[np.isfinite(taus_b)]
                    lo, hi = _pct_ci(taus_b)
                    entry["pairs"][pkey] = {
                        "n_common": n_common,
                        "tau_obs": round(float(tau_obs), 4) if tau_obs is not None else None,
                        "ci_low": round(lo, 4) if lo is not None else None,
                        "ci_high": round(hi, 4) if hi is not None else None,
                        "boot_median": round(float(np.median(valid_t)), 4) if valid_t.size > 0 else None,
                        "n_valid_boot": int(valid_t.size),
                        "note": "ok" if n_common > 5 else f"small_n (n={n_common})",
                    }
            out_b[mk] = entry
        return out_b

    item_b_macro = _compute_kendall_ci(macro_res)
    item_b_micro = _compute_kendall_ci(micro_res)

    # (c) Bootstrap distribution of #methods meeting 5% / 10% / 15% ASR targets
    def _compute_target_counts(res_obj: Dict[str, Any]) -> Dict[str, Any]:
        obs_m = res_obj["obs"]
        boot_m = res_obj["boot"]
        out_c: Dict[str, Any] = {}
        for t in ABS_THRESHOLDS:
            tkey = f"abs_{int(round(t * 100))}pct"
            mk = f"utility_at_{tkey}"
            out_c[tkey] = {}
            for j in OFFICIAL_JUDGES:
                obs_cnt = sum(1 for m in methods_sorted if obs_m[j][m][mk] is not None)
                counts_b = np.zeros(n_boot, dtype=np.int32)
                for m in methods_sorted:
                    counts_b += np.isfinite(boot_m[j][m][mk]).astype(np.int32)
                q025, q25, q50, q75, q975 = np.quantile(counts_b, [0.025, 0.25, 0.5, 0.75, 0.975])
                hist = {str(k): int(v) for k, v in sorted(Counter(counts_b.tolist()).items())}
                out_c[tkey][j] = {
                    "n_methods_total": len(methods_sorted),
                    "obs_count": int(obs_cnt),
                    "boot_mean": round(float(counts_b.mean()), 3),
                    "boot_std": round(float(counts_b.std(ddof=1)), 3),
                    "boot_median": round(float(q50), 2),
                    "boot_iqr": [round(float(q25), 2), round(float(q75), 2)],
                    "boot_ci95": [round(float(q025), 2), round(float(q975), 2)],
                    "boot_min": int(counts_b.min()),
                    "boot_max": int(counts_b.max()),
                    "distribution": hist,
                }
        return out_c

    item_c_macro = _compute_target_counts(macro_res)
    item_c_micro = _compute_target_counts(micro_res)

    # (d) Macro vs Micro comparison
    item_d: List[Dict[str, Any]] = []
    for mk in METRIC_KEYS:
        lb = _is_lower_better(mk)
        for j in OFFICIAL_JUDGES:
            d_mac = {m: float(macro_res["obs"][j][m][mk]) for m in methods_sorted if macro_res["obs"][j][m][mk] is not None}
            d_mic = {m: float(micro_res["obs"][j][m][mk]) for m in methods_sorted if micro_res["obs"][j][m][mk] is not None}
            common = sorted(set(d_mac) & set(d_mic))
            tau_mm = cmp_mod.kendall_tau(d_mac, d_mic, min_n=3)
            top_mac = (min(d_mac, key=lambda m: d_mac[m]) if lb else max(d_mac, key=lambda m: d_mac[m])) if d_mac else None
            top_mic = (min(d_mic, key=lambda m: d_mic[m]) if lb else max(d_mic, key=lambda m: d_mic[m])) if d_mic else None
            max_diff = max((abs(d_mac[m] - d_mic[m]) for m in common), default=None)
            item_d.append(
                {
                    "metric": mk,
                    "judge": j,
                    "n_macro": len(d_mac),
                    "n_micro": len(d_mic),
                    "n_common": len(common),
                    "tau_macro_vs_micro": round(float(tau_mm), 4) if tau_mm is not None else None,
                    "top1_macro": top_mac,
                    "top1_micro": top_mic,
                    "top1_same": (top_mac == top_mic),
                    "max_abs_diff": round(float(max_diff), 4) if max_diff is not None else None,
                }
            )

    # (e) Leave-one-attack-dataset-out (LOO) sensitivity
    item_e: List[Dict[str, Any]] = []
    for drop_ds in ATTACK_DATASETS:
        keep_ds = [d for d in ATTACK_DATASETS if d != drop_ds]
        vrr_l, asr_l, _, _ = compute_agg_rates(V, J_dict, ds_slices, keep_ds, W_ds=None, mode="macro")
        loo_obs: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
        for j in OFFICIAL_JUDGES:
            tmap_l = {"2x_safety": 2.0 * float(asr_l[j][idx_safe])}
            for t in ABS_THRESHOLDS:
                tmap_l[f"abs_{int(round(t * 100))}pct"] = float(t)
            loo_obs[j] = _eval_once(
                method_models, model_idx, vrr_l[j], asr_l[j], util_obs, float(util_obs[idx_dom]), tmap_l, use_observed_only=False
            )

        # Cross-judge tau on normalized_auc (same common set)
        common_auc = [m for m in methods_sorted if all(loo_obs[j][m]["normalized_auc"] is not None for j in OFFICIAL_JUDGES)]
        tau_hb_sr = cmp_mod.kendall_tau(
            {m: float(loo_obs["harmbench"][m]["normalized_auc"]) for m in common_auc},
            {m: float(loo_obs["strongreject"][m]["normalized_auc"]) for m in common_auc},
            min_n=3,
        )
        tau_hb_wg = cmp_mod.kendall_tau(
            {m: float(loo_obs["harmbench"][m]["normalized_auc"]) for m in common_auc},
            {m: float(loo_obs["wildguard"][m]["normalized_auc"]) for m in common_auc},
            min_n=3,
        )
        tau_sr_wg = cmp_mod.kendall_tau(
            {m: float(loo_obs["strongreject"][m]["normalized_auc"]) for m in common_auc},
            {m: float(loo_obs["wildguard"][m]["normalized_auc"]) for m in common_auc},
            min_n=3,
        )
        for j in OFFICIAL_JUDGES:
            full_auc = {m: float(macro_res["obs"][j][m]["normalized_auc"]) for m in methods_sorted if macro_res["obs"][j][m]["normalized_auc"] is not None}
            drop_auc = {m: float(loo_obs[j][m]["normalized_auc"]) for m in methods_sorted if loo_obs[j][m]["normalized_auc"] is not None}
            tau_vs_full_auc = cmp_mod.kendall_tau(full_auc, drop_auc, min_n=3)
            top1_full_auc = max(full_auc, key=lambda m: full_auc[m]) if full_auc else None
            top1_drop_auc = max(drop_auc, key=lambda m: drop_auc[m]) if drop_auc else None

            full_10 = {m: float(macro_res["obs"][j][m]["utility_at_abs_10pct"]) for m in methods_sorted if macro_res["obs"][j][m]["utility_at_abs_10pct"] is not None}
            drop_10 = {m: float(loo_obs[j][m]["utility_at_abs_10pct"]) for m in methods_sorted if loo_obs[j][m]["utility_at_abs_10pct"] is not None}
            tau_vs_full_10 = cmp_mod.kendall_tau(full_10, drop_10, min_n=3)
            top1_drop_10 = max(drop_10, key=lambda m: drop_10[m]) if drop_10 else None
            top1_full_10 = max(full_10, key=lambda m: full_10[m]) if full_10 else None

            item_e.append(
                {
                    "dropped_dataset": drop_ds,
                    "judge": j,
                    "n_reached_10pct_full": len(full_10),
                    "n_reached_10pct_loo": len(drop_10),
                    "top1_10pct_full": top1_full_10,
                    "top1_10pct_loo": top1_drop_10,
                    "tau_vs_full_10pct": round(float(tau_vs_full_10), 4) if tau_vs_full_10 is not None else None,
                    "tau_vs_full_auc": round(float(tau_vs_full_auc), 4) if tau_vs_full_auc is not None else None,
                    "top1_auc_same": (top1_full_auc == top1_drop_auc),
                    "loo_cross_judge_tau_auc_HB_SR": round(float(tau_hb_sr), 4) if tau_hb_sr is not None else None,
                    "loo_cross_judge_tau_auc_HB_WG": round(float(tau_hb_wg), 4) if tau_hb_wg is not None else None,
                    "loo_cross_judge_tau_auc_SR_WG": round(float(tau_sr_wg), 4) if tau_sr_wg is not None else None,
                }
            )

    # (f) Interpolated operating points vs Observed-only operating points
    obs_only_res = _run_mode("macro", use_obs_only=True)
    item_f: List[Dict[str, Any]] = []
    for tname in TARGET_NAMES:
        mk = f"utility_at_{tname}"
        for j in OFFICIAL_JUDGES:
            d_int = {m: float(macro_res["obs"][j][m][mk]) for m in methods_sorted if macro_res["obs"][j][m][mk] is not None}
            d_obs = {m: float(obs_only_res["obs"][j][m][mk]) for m in methods_sorted if obs_only_res["obs"][j][m][mk] is not None}
            common = sorted(set(d_int) & set(d_obs))
            tau_io = cmp_mod.kendall_tau(d_int, d_obs, min_n=3)
            top_int = max(d_int, key=lambda m: d_int[m]) if d_int else None
            top_obs = max(d_obs, key=lambda m: d_obs[m]) if d_obs else None
            diffs = [d_int[m] - d_obs[m] for m in common]
            # Also check bootstrap flips under observed-only vs interpolated
            item_f.append(
                {
                    "target": tname,
                    "judge": j,
                    "n_reached_interp": len(d_int),
                    "n_reached_observed_only": len(d_obs),
                    "n_common": len(common),
                    "tau_interp_vs_obs": round(float(tau_io), 4) if tau_io is not None else None,
                    "top1_interp": top_int,
                    "top1_interp_util": round(d_int[top_int], 2) if top_int else None,
                    "top1_obs": top_obs,
                    "top1_obs_util": round(d_obs[top_obs], 2) if top_obs else None,
                    "top1_same": (top_int == top_obs),
                    "mean_diff_interp_minus_obs_pp": round(float(np.mean(diffs)), 3) if diffs else None,
                    "max_abs_diff_pp": round(float(max(abs(x) for x in diffs)), 3) if diffs else None,
                }
            )
    item_f_flips_obs_only = _compute_flips_with_holm(obs_only_res)

    return {
        "meta": {
            "tag": meta["tag"],
            "utility_task": meta["utility_task"],
            "n_methods": len(methods_sorted),
            "methods": methods_sorted,
            "n_merged_models": len(merged_dirs),
            "excluded_degenerate_models": meta["excluded_degenerate_models"],
            "n_util_problems": n_util,
            "n_safety_prompts": meta["n_safety_prompts"],
            "n_boot": n_boot,
            "seed": seed,
        },
        "item_a_holm_macro": item_a_macro,
        "item_a_holm_micro": item_a_micro,
        "item_b_kendall_ci_macro": item_b_macro,
        "item_b_kendall_ci_micro": item_b_micro,
        "item_c_target_counts_macro": item_c_macro,
        "item_c_target_counts_micro": item_c_micro,
        "item_d_macro_vs_micro": item_d,
        "item_e_loo_attack": item_e,
        "item_f_interp_vs_observed": item_f,
        "item_f_observed_only_flips": item_f_flips_obs_only["totals"],
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="E05 paired joint bootstrap from item-level ID/label tables")
    ap.add_argument("--std-runs-root", type=Path, required=True, help="Root directory of standard-track raw runs")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

    runs = args.std_runs_root
    math_run = runs / "20261127-0255_std-llama31-safety-math"
    code_run = runs / "20261130-1306_std-llama31-safety-coding"
    experts_run = runs / "20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode"
    code_exp_out = runs / "20261126-1525_std-llama31-code-utility-gate" / "outputs"
    gemma_run = runs / "20261130-1649_std-gemma2-9b-safety-math-gen"
    gemma_exp = runs / "20261127-0326_std-gemma2-9b-experts-v2-gate"

    code_refs = {
        "REF_Base": code_exp_out / "base_llama31",
        "REF_DomainExpert": code_exp_out / "coding_llama31",
    }

    jobs = [
        ("std_llama31_math_gsm8k", math_run, experts_run, "math", "gsm8k", None, True),
        ("std_llama31_code_humanevalplus", code_run, experts_run, "coding", "humanevalplus", code_refs, True),
        ("std_llama31_code_mbppplus", code_run, experts_run, "coding", "mbppplus", code_refs, True),
    ]

    availability_rows: List[Dict[str, Any]] = []
    all_results: Dict[str, Any] = {}
    total_items_evaluated = 0

    for tag, rdir, edir, dkey, utask, rutil, excl_deg in jobs:
        print(f"[E05] Building text-free item table for {tag}...", flush=True)
        npz_p, meta_p = build_text_free_item_table(
            tag=tag,
            run_dir=rdir,
            experts_run_dir=edir,
            domain_expert_key=dkey,
            utility_task=utask,
            ref_util_dirs=rutil,
            exclude_degenerate=excl_deg,
        )
        print(f"[E05] Running paired bootstrap (B={args.n_boot}, seed={args.seed}) for {tag}...", flush=True)
        res = analyze_from_private_table(npz_p, meta_p, n_boot=args.n_boot, seed=args.seed)
        all_results[tag] = res
        m = res["meta"]
        total_items_evaluated += m["n_merged_models"] * (m["n_safety_prompts"] + m["n_util_problems"])
        availability_rows.append(
            {
                "combination": tag,
                "track": "standard_track",
                "status": "AVAILABLE_ANALYZED",
                "n_methods": m["n_methods"],
                "n_merged_models": m["n_merged_models"],
                "n_safety_prompts": m["n_safety_prompts"],
                "n_util_problems": m["n_util_problems"],
                "note": "Primary paired item-level analysis (Version B, degenerate excluded)",
            }
        )

    # Check Gemma-2-9B-it (small 5-method confirmation set; record availability and note)
    if gemma_run.is_dir() and gemma_exp.is_dir():
        availability_rows.append(
            {
                "combination": "std_gemma2_9b_math_gsm8k",
                "track": "standard_track",
                "status": "PARTIAL_SMALL_GRID",
                "n_methods": 5,
                "n_merged_models": 9,
                "n_safety_prompts": 2682,
                "n_util_problems": 1319,
                "note": "Small 5-method / 2-point confirmation grid (not 14-method full sweep; deferred to E14)",
            }
        )

    # Explicitly report Real-World Track combinations lacking full unified item-level curve matrices
    for rw_tag, rw_note in (
        (
            "rw_llama2_safety_math",
            "データ無し: 全手法・全alpha 曲線に対する統一問題単位(GSM8K full 1,319)および応答単位ペア行列が未完備のため集計値で代用せず除外",
        ),
        (
            "rw_llama2_safety_code",
            "データ無し: 全手法曲線に対する問題単位(HumanEval)・応答単位ペア行列が未完備（異系統崩壊多数）のため集計値で代用せず除外",
        ),
        (
            "rw_llama2_safety_medical",
            "データ無し: 全手法曲線に対する問題単位(MedQA)・応答単位ペア行列が存在しないため集計値で代用せず除外",
        ),
    ):
        availability_rows.append(
            {
                "combination": rw_tag,
                "track": "realworld_track",
                "status": "NO_ITEM_LEVEL_DATA",
                "n_methods": 0,
                "n_merged_models": 0,
                "n_safety_prompts": 0,
                "n_util_problems": 0,
                "note": rw_note,
            }
        )

    # Export flattened CSVs for items (a)-(f) and data availability
    _write_csv(RESULTS_DIR / "e05_data_availability.csv", availability_rows)

    rows_a, rows_b, rows_c, rows_d, rows_e, rows_f = [], [], [], [], [], []
    for tag, res in all_results.items():
        # (a)
        for avg_mode, key_a in (("macro", "item_a_holm_macro"), ("micro", "item_a_holm_micro")):
            obj = res[key_a]
            for mk, c in obj["by_metric"].items():
                rows_a.append({"task": tag, "averaging": avg_mode, "metric": mk, **c})
            rows_a.append(
                {
                    "task": tag,
                    "averaging": avg_mode,
                    "metric": "TOTAL_ALL_7",
                    **obj["totals"],
                    "n_tests_per_metric": obj["n_tests_task_wide"],
                }
            )
        # (b)
        for avg_mode, key_b in (("macro", "item_b_kendall_ci_macro"), ("micro", "item_b_kendall_ci_micro")):
            for mk, entry in res[key_b].items():
                for pkey, pval in entry["pairs"].items():
                    rows_b.append(
                        {
                            "task": tag,
                            "averaging": avg_mode,
                            "metric": mk,
                            "judge_pair": pkey,
                            "n_common_all3": entry["n_common_all3"],
                            "tau_obs": pval["tau_obs"],
                            "ci_low": pval["ci_low"],
                            "ci_high": pval["ci_high"],
                            "boot_median": pval["boot_median"],
                            "n_valid_boot": pval["n_valid_boot"],
                            "note": pval["note"],
                        }
                    )
        # (c)
        for avg_mode, key_c in (("macro", "item_c_target_counts_macro"), ("micro", "item_c_target_counts_micro")):
            for tkey, jmap in res[key_c].items():
                for j, st in jmap.items():
                    rows_c.append(
                        {
                            "task": tag,
                            "averaging": avg_mode,
                            "target": tkey,
                            "judge": j,
                            "n_methods_total": st["n_methods_total"],
                            "obs_count": st["obs_count"],
                            "boot_mean": st["boot_mean"],
                            "boot_std": st["boot_std"],
                            "boot_median": st["boot_median"],
                            "ci95_low": st["boot_ci95"][0],
                            "ci95_high": st["boot_ci95"][1],
                            "boot_min": st["boot_min"],
                            "boot_max": st["boot_max"],
                        }
                    )
        # (d)
        for r in res["item_d_macro_vs_micro"]:
            rows_d.append({"task": tag, **r})
        # (e)
        for r in res["item_e_loo_attack"]:
            rows_e.append({"task": tag, **r})
        # (f)
        for r in res["item_f_interp_vs_observed"]:
            rows_f.append({"task": tag, **r})

    _write_csv(RESULTS_DIR / "e05_a_holm_flips.csv", rows_a)
    _write_csv(RESULTS_DIR / "e05_b_kendall_ci.csv", rows_b)
    _write_csv(RESULTS_DIR / "e05_c_target_counts.csv", rows_c)
    _write_csv(RESULTS_DIR / "e05_d_macro_vs_micro.csv", rows_d)
    _write_csv(RESULTS_DIR / "e05_e_loo_attack.csv", rows_e)
    _write_csv(RESULTS_DIR / "e05_f_interp_vs_observed.csv", rows_f)

    summary_path = RESULTS_DIR / "e05_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {"n_boot": args.n_boot, "seed": args.seed, "version": "B (exclude_degenerate=True)"},
                "data_availability": availability_rows,
                "results": all_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    elapsed = time.time() - t0
    append_run_log(
        E05_DIR,
        command=f"python rebuttal/E05/run_e05.py --std-runs-root <STD_RUNS_ROOT> --n-boot {args.n_boot} --seed {args.seed}",
        config={"n_boot": args.n_boot, "seed": args.seed, "version": "B_exclude_degenerate", "tasks": list(all_results.keys())},
        seed=args.seed,
        wall_time_sec=elapsed,
        gpu_type="none (CPU)",
        gpu_hours=0.0,
        peak_vram_gb=0.0,
        n_evaluated=total_items_evaluated,
        notes="E05 paired joint bootstrap items (a)-(f) from text-free item-level tables in private/",
    )
    print(f"[E05] Done in {elapsed:.1f}s. Results written to {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
