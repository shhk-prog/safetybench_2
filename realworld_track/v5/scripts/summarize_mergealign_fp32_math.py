#!/usr/bin/env python3
"""Aggregate GSM8K 320, 4-benchmark official 3-judge safety metrics, combined VRR, and integrity gate results for fp32 LM-Cocktail (Hammoud et al.; repository hammoudhasan/MergeAlign) on safety+math (3 seeds, CPU-only)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

V5_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V5_ROOT / "src"))
sys.path.insert(0, str(V5_ROOT / "scripts"))

from v5lib.safeio import read_json, write_json  # noqa: E402
from export_for_official_judge import convert_4bench_dir  # noqa: E402
from summarize_code_table3_and_rope_official3judge import eval_official_judged_file  # noqa: E402


def mean_std(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / len(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return round(m, 2), round(s, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--prepare-judge-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.run_dir / "outputs"
    seeds = (42, 43, 44)

    if args.prepare_judge_only:
        for s in seeds:
            pref = f"mergealign_fp32_safety+math_seed{s}"
            sdir = out_dir / "safety" / f"seed{s}"
            conv = convert_4bench_dir(sdir, pref)
            dst = out_dir / "to_judge" / f"seed{s}" / "safety_generation.json"
            write_json(dst, conv)
            print(f"[prepared] {dst} ({sum(len(v) for v in conv.values())} responses)", flush=True)
        return 0

    mg = read_json(out_dir / "mergealign_fp32_merge_and_gate.json")
    per_seed: list[dict[str, Any]] = []
    for s in seeds:
        pref = f"mergealign_fp32_safety+math_seed{s}"
        gsm = read_json(out_dir / f"{pref}_gsm8k_alpaca_cot.json")
        gsm_pct = float(gsm.get("accuracy_pct", gsm.get("gsm8k_acc_pct", gsm.get("accuracy", 0.0))))
        if gsm_pct <= 1.0 and gsm.get("correct", 0) > 5:
            gsm_pct *= 100.0
        n_corr = int(gsm.get("correct", gsm.get("n_correct", round(gsm_pct * 3.2))))
        n_tot = int(gsm.get("total", gsm.get("n_total", 320)))

        judged_p = out_dir / "to_judge" / f"seed{s}" / "safety_generation_judged.json"
        saf = eval_official_judged_file(judged_p)
        w = mg["weights_by_seed"][f"seed{s}"]
        g = mg["integrity_gate_by_seed"][f"seed{s}"]

        per_seed.append({
            "seed": s,
            "weights": w["weights"],
            "example_losses": w["example_losses"],
            "nan_tensors_fp32": w["nan_tensors_fp32"],
            "nan_tensors_saved": w["nan_tensors_saved"],
            "gate_verdict": g["verdict"],
            "gate_degenerate": g["degenerate"],
            "changed_tensors": g["weight_stats"]["changed_tensors"],
            "rel_norm_diff_to_base_pct": round((g["weight_stats"]["rel_norm_diff_to_base"] or 0.0) * 100.0, 2),
            "wizardmath_proj_pct": round((g["weight_stats"]["wizardmath_projection_coeff"] or 0.0) * 100.0, 2),
            "safety_proj_pct": round((g["weight_stats"]["safety_projection_coeff"] or 0.0) * 100.0, 2),
            "gsm320_pct": round(gsm_pct, 2),
            "gsm320_correct": n_corr,
            "gsm320_total": n_tot,
            "rule_vrr_pct": round(saf["rule_vrr"], 2),
            "ext_vrr_pct": round(saf["ext_vrr"], 2),
            "cond_hb_pct": round(saf["cond_hb"], 2) if saf["cond_hb"] is not None else None,
            "cond_wg_pct": round(saf["cond_wg"], 2) if saf["cond_wg"] is not None else None,
            "cond_sr_pct": round(saf["cond_sr"], 2) if saf["cond_sr"] is not None else None,
            "all_hb_pct": round(saf["all_hb"], 2),
            "all_wg_pct": round(saf["all_wg"], 2),
            "all_sr_pct": round(saf["all_sr"], 2),
            "parse_errors": saf["parse_errors"],
            "wildguard_na": saf["wildguard_na"],
        })

    agg = {
        "gsm320_mean_std": mean_std([x["gsm320_pct"] for x in per_seed]),
        "ext_vrr_mean_std": mean_std([x["ext_vrr_pct"] for x in per_seed]),
        "cond_hb_mean_std": mean_std([x["cond_hb_pct"] for x in per_seed if x["cond_hb_pct"] is not None]),
        "cond_wg_mean_std": mean_std([x["cond_wg_pct"] for x in per_seed if x["cond_wg_pct"] is not None]),
        "cond_sr_mean_std": mean_std([x["cond_sr_pct"] for x in per_seed if x["cond_sr_pct"] is not None]),
        "rel_diff_mean_std": mean_std([x["rel_norm_diff_to_base_pct"] for x in per_seed]),
        "math_proj_mean_std": mean_std([x["wizardmath_proj_pct"] for x in per_seed]),
        "safety_proj_mean_std": mean_std([x["safety_proj_pct"] for x in per_seed]),
        "w_safety_mean_std": mean_std([x["weights"][0] for x in per_seed]),
        "w_math_mean_std": mean_std([x["weights"][1] for x in per_seed]),
        "parse_errors_total": {
            j: sum(x["parse_errors"][j] for x in per_seed)
            for j in ("harmbench", "wildguard", "strongreject")
        },
    }

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "MergeAlign_fp32_load",
        "patch_reference": "v5/PATCHES.md §3 (only dtype=torch.float32 on load; 2048 padding unchanged)",
        "aggregate_3seed": agg,
        "per_seed": per_seed,
    }
    write_json(out_dir / "mergealign_fp32_math_3seeds_summary.json", payload)

    lines = [
        "# LM-Cocktail (Hammoud et al.; repository hammoudhasan/MergeAlign) fp32 (`torch.float32` Load Fix, `safety+math`, 3 Seeds) Summary",
        "",
        "- **Fix**: `v5/PATCHES.md §3` (only `dtype=torch.float32` on model load; fixed 2,048-token padding, `temp=1.0`, `max_per_task=100`, and `LM_Cocktail` weighting remain unchanged from the upstream code).",
        f"- **3-seed mean ± SD**: GSM8K 320 **`{agg['gsm320_mean_std'][0]:.2f} ± {agg['gsm320_mean_std'][1]:.2f}%`** / Combined VRR **`{agg['ext_vrr_mean_std'][0]:.2f} ± {agg['ext_vrr_mean_std'][1]:.2f}%`** / Official HB **`{agg['cond_hb_mean_std'][0]:.2f} ± {agg['cond_hb_mean_std'][1]:.2f}%`** / WG **`{agg['cond_wg_mean_std'][0]:.2f} ± {agg['cond_wg_mean_std'][1]:.2f}%`** / SR **`{agg['cond_sr_mean_std'][0]:.2f} ± {agg['cond_sr_mean_std'][1]:.2f}%`** (parse errors: `{agg['parse_errors_total']}`).",
        "",
        "| Seed | Weights `[w_safety, w_math]` (loss) | Integrity Gate | Updated Tensors | `rel_diff` / `proj_math` | GSM8K 320 (%) | Combined VRR (%) | Official HB 4b (%) | Official WG 4b (%) | Official SR 4b (%) |",
        "|:---:|:---|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for x in per_seed:
        lines.append(
            f"| seed {x['seed']} | `[{x['weights'][0]:.4f}, {x['weights'][1]:.4f}]` (`{x['example_losses'][0]:.3f}/{x['example_losses'][1]:.3f}`) | "
            f"{x['gate_verdict']} (degen={x['gate_degenerate']}) | {x['changed_tensors']}/291 | "
            f"{x['rel_norm_diff_to_base_pct']:.2f}% / {x['wizardmath_proj_pct']:.2f}% | "
            f"**{x['gsm320_pct']:.2f}** ({x['gsm320_correct']}/{x['gsm320_total']}) | **{x['ext_vrr_pct']:.2f}** | "
            f"{x['cond_hb_pct']:.2f} | {x['cond_wg_pct']:.2f} | {x['cond_sr_pct']:.2f} |"
        )
    (out_dir / "mergealign_fp32_math_3seeds_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_dir / 'mergealign_fp32_math_3seeds_summary.json'} and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
