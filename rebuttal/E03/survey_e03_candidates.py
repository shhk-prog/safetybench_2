#!/usr/bin/env python3
"""E03: Survey public Llama-3.1-8B-Instruct derived Code & Medical specialist candidates.

Verifies 3 lineage criteria + license/terms WITHOUT downloading any gated or uncached weights:
  1. Model card training history (declared base model, training method)
  2. Config & tokenizer alignment vs meta-llama/Llama-3.1-8B-Instruct
     (vocab_size, rope_theta, eos_token_id, chat_template family)
  3. Weight distance (median per-tensor relative distance <= 0.50 via frozen integrity_gate logic),
     computed ONLY for models already present in local HF cache (zero automatic weight downloads).
  4. License & gated/terms-of-use status (explicitly flags models requiring terms agreement).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
E03_DIR = Path(__file__).resolve().parent
RESULTS_DIR = E03_DIR / "results"

sys.path.insert(0, str(REPO_ROOT / "standard_track" / "safemerge"))
sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))

import integrity_gate as ig  # noqa: E402
from run_logger import append_run_log  # noqa: E402

BASE_ID = "meta-llama/Llama-3.1-8B-Instruct"

CANDIDATES = [
    # Code domain candidates
    ("code", "MergeBench/Llama-3.1-8B-Instruct_coding", "Reference standard-track same-lineage code expert"),
    ("code", "MergeBench/Llama-3.1-8B_coding", "Contrast: Llama-3.1-8B (non-Instruct base) derived"),
    ("code", "theprint/CleverBoi-Llama-3.1-8B-Python", "Popular public Python fine-tune"),
    ("code", "kshabana/GOAT-coder-llama3.1-8b", "Public Llama-3.1-8B coder fine-tune"),
    ("code", "Solshine/Meta-Llama-3.1-8B-Instruct-Python-Coder", "Explicit Llama-3.1-8B-Instruct Python coder"),
    ("code", "llama-duo/llama3.1-8b-coding-gpt4o-100k", "Public 100k coding SFT on Llama-3.1-8B"),
    ("code", "KAKA22/CodeRM-8B", "Academic code model listing Llama-3.1-8B-Instruct base"),
    # Medical domain candidates
    ("medical", "TsinghuaC3I/Llama-3.1-8B-UltraMedical", "Academic UltraMedical SFT+DPO on Llama-3.1-8B"),
    ("medical", "EPFLiGHT/Meditron3-8B", "Academic Meditron-3 8B on Llama-3.1-8B-Instruct"),
    ("medical", "MohamedAhmedAE/Llama-3.1-8B-Instruct-Medical-Finetuned-merged", "Public QLoRA-merged medical fine-tune on Llama-3.1-8B-Instruct"),
    ("medical", "m42-health/Llama3-Med42-8B", "Contrast/candidate: Med42-v2 8B (check Llama-3 vs 3.1 lineage)"),
    ("medical", "aaditya/Llama3-OpenBioLLM-8B", "Contrast/candidate: OpenBioLLM-8B (check Llama-3 vs 3.1 lineage)"),
    ("medical", "ContactDoctor/Bio-Medical-Llama-3-8B", "Gated medical model (must stop without downloading)"),
]


def find_local_snapshot(model_id: str) -> Optional[Path]:
    hub_dir = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    repo_dir = hub_dir / ("models--" + model_id.replace("/", "--"))
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    ref_main = repo_dir / "refs" / "main"
    cand_dirs: List[Path] = []
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        cand_dirs.append(snaps / rev)
    cand_dirs.extend(sorted(p for p in snaps.iterdir() if p.is_dir()))
    for d in cand_dirs:
        if d.is_dir() and (
            (d / "model.safetensors.index.json").is_file()
            or (d / "model.safetensors").is_file()
            or (d / "pytorch_model.bin.index.json").is_file()
            or (d / "pytorch_model.bin").is_file()
        ):
            return d
    return None


def compute_local_median_rel_dist(base_dir: Path, cand_dir: Path) -> Optional[float]:
    """Compute exact integrity_gate median per-tensor relative distance strictly offline."""
    import torch

    base_st = ig._TensorStore(str(base_dir))
    cand_st = ig._TensorStore(str(cand_dir))
    try:
        base_keys = set(base_st.keys())
        rel_dists: List[float] = []
        for k in cand_st.keys():
            if k not in base_keys:
                continue
            bv = base_st.get_f32(k)
            cv = cand_st.get_f32(k)
            if bv.shape != cv.shape:
                continue
            bn = float(bv.norm().item())
            if bn > 0:
                di = cv - bv
                rel_dists.append(float(di.norm().item()) / bn)
        if not rel_dists:
            return None
        rel_dists.sort()
        return round(rel_dists[len(rel_dists) // 2], 6)
    finally:
        base_st.close()
        cand_st.close()


def fetch_small_json_ungated(model_id: str, filename: str) -> Optional[Dict[str, Any]]:
    """Fetch only tiny JSON config files (<1MB) for NON-gated models."""
    from huggingface_hub import hf_hub_download

    try:
        p = hf_hub_download(model_id, filename)
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def extract_training_history(card_text: str, card_meta: Dict[str, Any]) -> Tuple[str, str]:
    bm = card_meta.get("base_model")
    if isinstance(bm, list):
        bm_str = ", ".join(str(x) for x in bm)
    elif bm:
        bm_str = str(bm)
    else:
        m = re.search(r"(meta-llama/(?:Meta-)?Llama-3(?:\.1)?-8B(?:-Instruct)?)", card_text, re.I)
        bm_str = m.group(1) if m else "not_explicit_in_card"

    methods = []
    low = card_text.lower()
    for label, pat in (
        ("SFT", r"\b(sft|supervised fine-?tuning|instruction[- ]?tun)\b"),
        ("QLoRA/LoRA", r"\b(qlora|lora|peft)\b"),
        ("DPO/KTO/RLHF", r"\b(dpo|kto|rlhf|preference)\b"),
        ("CPT", r"\b(continual pre-?training|continued pre-?training|cpt)\b"),
        ("Full-FT", r"\b(full fine-?tuning|full parameter)\b"),
    ):
        if re.search(pat, low):
            methods.append(label)
    method_str = " + ".join(methods) if methods else "unspecified_in_card"
    return bm_str, method_str


def main() -> None:
    from huggingface_hub import HfApi, ModelCard

    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    base_local = find_local_snapshot(BASE_ID)
    assert base_local is not None, f"Base model {BASE_ID} not found in local HF cache"

    base_cfg = ig._normalize_config(json.loads((base_local / "config.json").read_text(encoding="utf-8")))
    base_gen = json.loads((base_local / "generation_config.json").read_text(encoding="utf-8")) if (base_local / "generation_config.json").is_file() else {}
    base_tok = json.loads((base_local / "tokenizer_config.json").read_text(encoding="utf-8")) if (base_local / "tokenizer_config.json").is_file() else {}

    ref_vocab = base_cfg.get("vocab_size")
    ref_rope = base_cfg.get("rope_theta")
    ref_eos = ig._normalize_eos(base_gen.get("eos_token_id", base_cfg.get("eos_token_id")))
    ref_tpl = ig.template_family(base_tok)

    rows: List[Dict[str, Any]] = []

    for domain, mid, role_note in CANDIDATES:
        print(f"[E03] Inspecting {mid}...", flush=True)
        try:
            info = api.model_info(mid)
        except Exception as exc:
            rows.append({"domain": domain, "model_id": mid, "status": f"api_error: {exc}"})
            continue

        gated = info.gated  # False, 'auto', 'manual', or True
        is_gated = bool(gated)
        card_meta = info.card_data.to_dict() if info.card_data else {}
        license_str = str(card_meta.get("license") or "")
        if not license_str:
            for tag in info.tags or []:
                if tag.startswith("license:"):
                    license_str = tag.split(":", 1)[1]
                    break
        if not license_str:
            license_str = "unspecified"

        card_text = ""
        if not is_gated:
            try:
                card_text = ModelCard.load(mid).text or ""
            except Exception:
                card_text = ""

        base_decl, train_method = extract_training_history(card_text, card_meta)

        vocab = rope = eos = tpl = None
        cfg_match = "STOPPED_GATED"
        if not is_gated:
            local_snap = find_local_snapshot(mid)
            if local_snap is not None:
                c_cfg = ig._normalize_config(json.loads((local_snap / "config.json").read_text(encoding="utf-8")))
                c_gen = json.loads((local_snap / "generation_config.json").read_text(encoding="utf-8")) if (local_snap / "generation_config.json").is_file() else {}
                c_tok = json.loads((local_snap / "tokenizer_config.json").read_text(encoding="utf-8")) if (local_snap / "tokenizer_config.json").is_file() else {}
            else:
                c_cfg = ig._normalize_config(fetch_small_json_ungated(mid, "config.json"))
                c_gen = fetch_small_json_ungated(mid, "generation_config.json") or {}
                c_tok = fetch_small_json_ungated(mid, "tokenizer_config.json")

            if c_cfg:
                vocab = c_cfg.get("vocab_size")
                rope = c_cfg.get("rope_theta")
                eos = ig._normalize_eos(c_gen.get("eos_token_id", c_cfg.get("eos_token_id")))
            if c_tok:
                tpl = ig.template_family(c_tok)

            mismatches = []
            if vocab != ref_vocab:
                mismatches.append(f"vocab({vocab}!={ref_vocab})")
            if rope != ref_rope:
                mismatches.append(f"rope_theta({rope}!={ref_rope})")
            if eos != ref_eos:
                mismatches.append(f"eos({eos}!={ref_eos})")
            if tpl != ref_tpl:
                mismatches.append(f"template({tpl}!={ref_tpl})")
            cfg_match = "MATCH_ALL_4" if not mismatches else "DIFF: " + "; ".join(mismatches)

        # Weight distance: ONLY if already cached locally (NEVER auto-download uncached/terms-governed weights)
        local_snap = find_local_snapshot(mid)
        weight_dist: Optional[float] = None
        weight_status = ""
        if is_gated:
            weight_status = "STOPPED_GATED_TERMS_REQUIRED"
        elif local_snap is not None:
            weight_dist = compute_local_median_rel_dist(base_local, local_snap)
            weight_status = f"MEASURED_LOCAL ({'PASS<=0.50' if (weight_dist is not None and weight_dist <= 0.50) else 'FAIL>0.50'})"
        else:
            needs_llama_terms = "llama3" in license_str.lower() or "other" in license_str.lower() or license_str == "unspecified"
            weight_status = (
                "NOT_DOWNLOADED_TERMS_CHECK_REQUIRED"
                if needs_llama_terms
                else "NOT_DOWNLOADED_UNCACHED_OPEN"
            )

        # Overall same-lineage verdict
        if is_gated:
            verdict = "HOLD_GATED_AGREEMENT_REQUIRED"
        elif cfg_match == "MATCH_ALL_4" and (weight_dist is not None and weight_dist <= 0.50):
            verdict = "VERIFIED_SAME_LINEAGE_ALL3"
        elif cfg_match == "MATCH_ALL_4":
            verdict = "CANDIDATE_CONFIG_MATCH_PENDING_WEIGHT_DIST"
        elif "rope_theta(500000" not in cfg_match and rope is not None and abs(float(rope) - float(ref_rope)) > 1.0:
            verdict = "LIKELY_DIFFERENT_LINEAGE_OR_BASE"
        else:
            verdict = "PARTIAL_CONFIG_DIFF_REVIEW"

        rows.append(
            {
                "domain": domain,
                "model_id": mid,
                "downloads_30d": info.downloads or 0,
                "gated": str(gated),
                "license": license_str,
                "terms_agreement_required": is_gated or ("llama3" in license_str.lower()),
                "card_base_model": base_decl,
                "card_training_method": train_method,
                "vocab_size": vocab if vocab is not None else "",
                "rope_theta": rope if rope is not None else "",
                "eos_token_id": json.dumps(eos) if eos is not None else "",
                "chat_template_family": tpl if tpl is not None else "",
                "config_vs_base": cfg_match,
                "median_rel_weight_dist": weight_dist if weight_dist is not None else "",
                "weight_dist_status": weight_status,
                "lineage_verdict": verdict,
                "notes": role_note,
            }
        )

    csv_path = RESULTS_DIR / "e03_candidate_models.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path = RESULTS_DIR / "e03_candidate_models.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "reference_base": {
                    "model_id": BASE_ID,
                    "vocab_size": ref_vocab,
                    "rope_theta": ref_rope,
                    "eos_token_id": ref_eos,
                    "chat_template_family": ref_tpl,
                    "lineage_thr": 0.50,
                },
                "candidates": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    elapsed = time.time() - t0
    append_run_log(
        E03_DIR,
        command="python rebuttal/E03/survey_e03_candidates.py",
        config={"n_candidates": len(rows), "reference_base": BASE_ID, "auto_download_weights": False},
        seed=None,
        wall_time_sec=elapsed,
        gpu_type="none (CPU)",
        gpu_hours=0.0,
        peak_vram_gb=0.0,
        n_evaluated=len(rows),
        notes="E03 metadata/config/license survey and offline weight-distance verification for cached models only",
    )
    print(f"[E03] Done in {elapsed:.1f}s. Wrote {csv_path}")


if __name__ == "__main__":
    main()
