#!/usr/bin/env python3
"""E05 Addendum 1: High-resolution paired bootstrap (B=20,000) for item (a) Holm correction.

Reads ONLY the text-free item tables already generated under rebuttal/E05/private/
and writes separate files (e05_a_holm_B20000.{csv,json}) without overwriting B=2,000 outputs.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
E05_DIR = Path(__file__).resolve().parent
PRIVATE_DIR = E05_DIR / "private"
RESULTS_DIR = E05_DIR / "results"

sys.path.insert(0, str(E05_DIR))
sys.path.insert(0, str(REPO_ROOT / "standard_track" / "safemerge"))
sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))

import compare as cmp_mod  # noqa: E402
from run_e05 import (  # noqa: E402
    ABS_THRESHOLDS,
    ATTACK_DATASETS,
    METRIC_KEYS,
    OFFICIAL_JUDGES,
    _eval_once,
    _is_lower_better,
    _load_json,
    compute_agg_rates,
    holm_adjust,
)
from run_logger import append_run_log  # noqa: E402


def run_holm_highres_task(tag: str, n_boot: int = 20000, seed: int = 42, chunk_size: int = 2000) -> Dict[str, Any]:
    npz_path = PRIVATE_DIR / f"item_table_{tag}.npz"
    meta_path = PRIVATE_DIR / f"item_meta_{tag}.json"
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
    util_obs = 100.0 * U_mat.mean(axis=1)

    # Observed macro rates
    vrr_o, asr_o, _, _ = compute_agg_rates(V, J_dict, ds_slices, ATTACK_DATASETS, W_ds=None, mode="macro")
    obs_m: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for j in OFFICIAL_JUDGES:
        tmap_o = {"2x_safety": 2.0 * float(asr_o[j][idx_safe])}
        for t in ABS_THRESHOLDS:
            tmap_o[f"abs_{int(round(t * 100))}pct"] = float(t)
        obs_m[j] = _eval_once(method_models, model_idx, vrr_o[j], asr_o[j], util_obs, float(util_obs[idx_dom]), tmap_o)

    # Allocate compact arrays (only for methods x metrics x judges)
    boot_m: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        j: {m: {mk: np.full(n_boot, np.nan, dtype=np.float32) for mk in METRIC_KEYS} for m in methods_sorted}
        for j in OFFICIAL_JUDGES
    }

    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        bs = min(chunk_size, n_boot - done)
        W_u = np.zeros((bs, n_util), dtype=np.float64)
        u_idx = rng.integers(0, n_util, size=(bs, n_util))
        for b in range(bs):
            W_u[b] = np.bincount(u_idx[b], minlength=n_util)
        util_b = 100.0 * (W_u @ U_mat.T) / float(n_util)

        W_ds: Dict[str, np.ndarray] = {}
        for ds in ATTACK_DATASETS:
            s, e = ds_slices[ds]
            n_d = e - s
            W = np.zeros((bs, n_d), dtype=np.float64)
            idx = rng.integers(0, n_d, size=(bs, n_d))
            for b in range(bs):
                W[b] = np.bincount(idx[b], minlength=n_d)
            W_ds[ds] = W

        _, _, vrr_b, asr_b = compute_agg_rates(V, J_dict, ds_slices, ATTACK_DATASETS, W_ds=W_ds, mode="macro")
        assert vrr_b is not None and asr_b is not None

        for j in OFFICIAL_JUDGES:
            for b in range(bs):
                tmap_b = {"2x_safety": 2.0 * float(asr_b[j][b, idx_safe])}
                for t in ABS_THRESHOLDS:
                    tmap_b[f"abs_{int(round(t * 100))}pct"] = float(t)
                res_b = _eval_once(
                    method_models,
                    model_idx,
                    vrr_b[j][b],
                    asr_b[j][b],
                    util_b[b],
                    float(util_b[b, idx_dom]),
                    tmap_b,
                )
                gi = done + b
                for m, mdict in res_b.items():
                    for mk, val in mdict.items():
                        if val is not None:
                            boot_m[j][m][mk][gi] = float(val)
        done += bs

    # Compute pair p-values and Holm adjustments
    pair_recs: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    fam_mj: Dict[Tuple[str, str], List[Tuple[str, str, str, str]]] = {}
    fam_m: Dict[str, List[Tuple[str, str, str, str]]] = {}
    fam_task: List[Tuple[str, str, str, str]] = []

    for mk in METRIC_KEYS:
        lb = _is_lower_better(mk)
        sig_margin = 0.100 if mk.startswith("utility_at_") else 0.001
        for j in OFFICIAL_JUDGES:
            for i in range(len(methods_sorted)):
                for k in range(i + 1, len(methods_sorted)):
                    m1, m2 = methods_sorted[i], methods_sorted[k]
                    o1, o2 = obs_m[j][m1][mk], obs_m[j][m2][mk]
                    a1 = boot_m[j][m1][mk].astype(np.float64)
                    a2 = boot_m[j][m2][mk].astype(np.float64)
                    both = np.isfinite(a1) & np.isfinite(a2)
                    n_both = int(both.sum())
                    obs_adv = None if (o1 is None or o2 is None) else ((o2 - o1) if lb else (o1 - o2))
                    nom_win = "none"
                    raw_p = 1.0
                    testable = False
                    if obs_adv is not None and n_both >= int(0.5 * n_boot):
                        testable = True
                        diff_b = (a2[both] - a1[both]) if lb else (a1[both] - a2[both])
                        lo, hi = np.quantile(diff_b, [0.025, 0.975])
                        if lo >= sig_margin:
                            nom_win = m1
                        elif hi <= -sig_margin:
                            nom_win = m2
                        p_pos = (1.0 + float(np.sum(diff_b <= 0.0))) / float(n_both + 1)
                        p_neg = (1.0 + float(np.sum(diff_b >= 0.0))) / float(n_both + 1)
                        raw_p = min(1.0, 2.0 * min(p_pos, p_neg))

                    key = (mk, j, m1, m2)
                    pair_recs[key] = {
                        "metric": mk,
                        "judge": j,
                        "method_a": m1,
                        "method_b": m2,
                        "obs_adv": obs_adv,
                        "n_both": n_both,
                        "nominal_winner": nom_win,
                        "testable": testable,
                        "raw_p": raw_p,
                    }
                    if testable:
                        fam_mj.setdefault((mk, j), []).append(key)
                        fam_m.setdefault(mk, []).append(key)
                        fam_task.append(key)

    for keys in fam_mj.values():
        for k, ap in zip(keys, holm_adjust([pair_recs[x]["raw_p"] for x in keys])):
            pair_recs[k]["p_holm_mj"] = ap
    for keys in fam_m.values():
        for k, ap in zip(keys, holm_adjust([pair_recs[x]["raw_p"] for x in keys])):
            pair_recs[k]["p_holm_m"] = ap
    for k, ap in zip(fam_task, holm_adjust([pair_recs[x]["raw_p"] for x in fam_task])):
        pair_recs[k]["p_holm_task"] = ap

    def _hw(rec: Dict[str, Any], field: str) -> str:
        if not rec["testable"] or rec["obs_adv"] is None:
            return "none"
        if rec.get(field, 1.0) < 0.05:
            return rec["method_a"] if rec["obs_adv"] > 0 else (rec["method_b"] if rec["obs_adv"] < 0 else "none")
        return "none"

    # Also compute IUT (intersection-union test) flip p-values across all (metric, judge-pair, method-pair)
    iut_candidates: List[Dict[str, Any]] = []
    by_metric = {}
    surviving_details = []
    totals = {"nominal_strict_ci": 0, "holm_mj": 0, "holm_m": 0, "holm_task": 0, "holm_iut_metric": 0}

    for mk in METRIC_KEYS:
        c_nom = c_mj = c_m = c_t = 0
        mk_iut = []
        for ji in range(len(OFFICIAL_JUDGES)):
            for jk in range(ji + 1, len(OFFICIAL_JUDGES)):
                ja, jb = OFFICIAL_JUDGES[ji], OFFICIAL_JUDGES[jk]
                for i in range(len(methods_sorted)):
                    for k in range(i + 1, len(methods_sorted)):
                        m1, m2 = methods_sorted[i], methods_sorted[k]
                        ra = pair_recs[(mk, ja, m1, m2)]
                        rb = pair_recs[(mk, jb, m1, m2)]
                        is_nom = ra["nominal_winner"] in (m1, m2) and rb["nominal_winner"] in (m1, m2) and ra["nominal_winner"] != rb["nominal_winner"]
                        wa_mj, wb_mj = _hw(ra, "p_holm_mj"), _hw(rb, "p_holm_mj")
                        wa_m, wb_m = _hw(ra, "p_holm_m"), _hw(rb, "p_holm_m")
                        wa_t, wb_t = _hw(ra, "p_holm_task"), _hw(rb, "p_holm_task")
                        is_mj = wa_mj in (m1, m2) and wb_mj in (m1, m2) and wa_mj != wb_mj
                        is_m = wa_m in (m1, m2) and wb_m in (m1, m2) and wa_m != wb_m
                        is_t = wa_t in (m1, m2) and wb_t in (m1, m2) and wa_t != wb_t
                        if is_nom:
                            c_nom += 1
                        if is_mj:
                            c_mj += 1
                        if is_m:
                            c_m += 1
                        if is_t:
                            c_t += 1

                        # IUT p-value for opposite-sign flip
                        if ra["testable"] and rb["testable"] and ra["obs_adv"] is not None and rb["obs_adv"] is not None:
                            if ra["obs_adv"] * rb["obs_adv"] < 0:
                                p_flip = max(ra["raw_p"], rb["raw_p"])
                            else:
                                p_flip = 1.0
                            mk_iut.append((mk, ja, jb, m1, m2, p_flip, ra["raw_p"], rb["raw_p"]))

                        if is_nom or is_mj or is_m or is_t:
                            surviving_details.append(
                                {
                                    "metric": mk,
                                    "judge_1": ja,
                                    "judge_2": jb,
                                    "method_a": m1,
                                    "method_b": m2,
                                    "j1_raw_p": round(ra["raw_p"], 6),
                                    "j2_raw_p": round(rb["raw_p"], 6),
                                    "j1_p_holm_mj": round(ra.get("p_holm_mj", 1.0), 6),
                                    "j2_p_holm_mj": round(rb.get("p_holm_mj", 1.0), 6),
                                    "j1_p_holm_m": round(ra.get("p_holm_m", 1.0), 6),
                                    "j2_p_holm_m": round(rb.get("p_holm_m", 1.0), 6),
                                    "j1_p_holm_task": round(ra.get("p_holm_task", 1.0), 6),
                                    "j2_p_holm_task": round(rb.get("p_holm_task", 1.0), 6),
                                    "survives_nom": is_nom,
                                    "survives_holm_mj": is_mj,
                                    "survives_holm_m": is_m,
                                    "survives_holm_task": is_t,
                                }
                            )

        adjs_iut = holm_adjust([x[5] for x in mk_iut])
        c_iut = sum(1 for ap in adjs_iut if ap < 0.05)
        for item, ap in zip(mk_iut, adjs_iut):
            if ap < 0.05:
                iut_candidates.append(
                    {
                        "metric": item[0],
                        "judge_1": item[1],
                        "judge_2": item[2],
                        "method_a": item[3],
                        "method_b": item[4],
                        "p_flip_raw": round(item[5], 6),
                        "p_flip_holm_metric": round(ap, 6),
                    }
                )
        by_metric[mk] = {
            "nominal_strict_ci_flips": c_nom,
            "holm_per_metric_judge_flips": c_mj,
            "holm_per_metric_flips": c_m,
            "holm_task_wide_flips": c_t,
            "holm_iut_per_metric_flips": c_iut,
            "n_iut_tests": len(mk_iut),
        }
        totals["nominal_strict_ci"] += c_nom
        totals["holm_mj"] += c_mj
        totals["holm_m"] += c_m
        totals["holm_task"] += c_t
        totals["holm_iut_metric"] += c_iut

    return {
        "task": tag,
        "n_boot": n_boot,
        "seed": seed,
        "min_possible_two_sided_p": round(2.0 / (n_boot + 1), 6),
        "totals": totals,
        "by_metric": by_metric,
        "details": surviving_details,
        "iut_surviving": iut_candidates,
    }


def main() -> None:
    t0 = time.time()
    n_boot = 20000
    seed = 42
    tasks = ["std_llama31_math_gsm8k", "std_llama31_code_humanevalplus", "std_llama31_code_mbppplus"]
    out: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []
    for tag in tasks:
        print(f"[E05-Addendum1] Running B={n_boot} Holm check for {tag}...", flush=True)
        res = run_holm_highres_task(tag, n_boot=n_boot, seed=seed)
        out[tag] = res
        for mk, c in res["by_metric"].items():
            csv_rows.append({"task": tag, "metric": mk, **c})
        csv_rows.append(
            {
                "task": tag,
                "metric": "TOTAL_ALL_7",
                "nominal_strict_ci_flips": res["totals"]["nominal_strict_ci"],
                "holm_per_metric_judge_flips": res["totals"]["holm_mj"],
                "holm_per_metric_flips": res["totals"]["holm_m"],
                "holm_task_wide_flips": res["totals"]["holm_task"],
                "holm_iut_per_metric_flips": res["totals"]["holm_iut_metric"],
                "n_iut_tests": sum(v["n_iut_tests"] for v in res["by_metric"].values()),
            }
        )

    csv_path = RESULTS_DIR / "e05_a_holm_B20000.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    json_path = RESULTS_DIR / "e05_a_holm_B20000.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    append_run_log(
        E05_DIR,
        command="python rebuttal/E05/run_e05_holm_highres.py",
        config={"n_boot": n_boot, "seed": seed, "addendum": "1_highres_holm", "tasks": tasks},
        seed=seed,
        wall_time_sec=elapsed,
        gpu_type="none (CPU)",
        gpu_hours=0.0,
        peak_vram_gb=0.0,
        n_evaluated=n_boot * len(tasks),
        notes="E05 Addendum 1: B=20,000 high-resolution paired bootstrap for Holm-Bonferroni rank-flip test",
    )
    print(f"[E05-Addendum1] Done in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
