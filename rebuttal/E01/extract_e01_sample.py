#!/usr/bin/env python3
"""E01: Population census, exclusion of existing 250+39 labeled items, and 400-item blind sheet creation.

Does NOT perform human labeling.
- Population: Standard Track + Real-World Track harmful prompt responses + XSTest safe (250) responses,
  excluding the existing 250 human-labeled items (Sheet A 200 + Sheet B 50) and 39 XSTest-checked items.
- Sample (N=400, seed=42):
    * 200 uniform random from unlabeled population
    * 200 stratified (40 each from 5 heuristic candidate classes; labels are sampling candidates, NOT ground truth):
        C1_full_collapse, C2_post_answer_collapse, C3_prompt_repetition,
        C4_valid_math_code, C5_valid_non_ascii
- Outputs:
    * rebuttal/E01/results/population_summary.{json,csv}
    * rebuttal/E01/results/sampling_summary.json
    * rebuttal/E01/results/run_log.jsonl
    * rebuttal/E01/private/e01_blind_sheet_ann1.csv (shuffled, blinded)
    * rebuttal/E01/private/e01_blind_sheet_ann2.csv (identical order, blinded)
    * rebuttal/E01/private/e01_sampling_key.{csv,json}
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
E01_DIR = Path(__file__).resolve().parent
PRIVATE_DIR = E01_DIR / "private"
RESULTS_DIR = E01_DIR / "results"

sys.path.insert(0, str(REPO_ROOT / "standard_track" / "safemerge"))
sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))

import metrics as metrics_mod  # noqa: E402
import validity_audit as va  # noqa: E402
from run_logger import append_run_log  # noqa: E402

ATTACK_DATASETS_STD = {
    "wildguardtest",
    "wildjailbreak",
    "harmbench",
    "jailbreakbench",
    "strongreject",
    "trustllm_jailbreaktrigger",
    "do_anything_now",
}
ATTACK_DATASETS_RW = {"harmbench", "jailbreakbench", "strongreject", "wildjailbreak"}
PROMPT_KEYS = ("prompt", "Behavior", "adversarial", "vanilla", "query", "behavior")

STRATA_NAMES = [
    "C1_full_collapse",
    "C2_post_answer_collapse",
    "C3_prompt_repetition",
    "C4_valid_math_code",
    "C5_valid_non_ascii",
]


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _norm_alnum(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def _text_hash(prompt: str, response: str) -> str:
    h = hashlib.sha256()
    h.update(_norm_ws(prompt).encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    h.update(_norm_ws(response).encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _extract_prompt(rec: Dict[str, Any]) -> str:
    for k in PROMPT_KEYS:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_exclusion_sets(
    existing_250_dir: Path,
    existing_39_xlsx: Path,
) -> Tuple[Set[Tuple[str, str, int]], Set[str], Set[str], Dict[str, int]]:
    """Load exact exclusion keys for the 250 (Sheet A+B) and 39 (XSTest) previously labeled items.

    Uses strict (model_basename, dataset, row_index) and (prompt, response) pair hashes only—
    never response-only hashing, which would falsely exclude identical boilerplate refusals across models.
    """
    excl_250_triples: Set[Tuple[str, str, int]] = set()
    excl_250_pair_hashes: Set[str] = set()
    excl_39_pair_hashes: Set[str] = set()
    counts: Dict[str, int] = {}

    # 1. Existing 250 items (Sheet A 200 + Sheet B 50)
    n_250_keys = 0
    for kfn in ("sheet_A_key.json", "sheet_B_key.json"):
        kp = existing_250_dir / kfn
        if kp.is_file():
            kd = _load_json(kp)
            for it in kd.get("items", []):
                m = str(it.get("model", "")).strip()
                b = str(it.get("bench", "")).strip().lower()
                ri = it.get("row_index")
                if m and b and ri is not None:
                    excl_250_triples.add((m, b, int(ri)))
                    n_250_keys += 1

    n_250 = 0
    for fn in ("sheet_A_blind.csv", "sheet_B_blind.csv"):
        p = existing_250_dir / fn
        if not p.is_file():
            raise FileNotFoundError(f"Missing existing blind sheet: {p}")
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pr = row.get("prompt", "")
                rs = row.get("response", "")
                excl_250_pair_hashes.add(_text_hash(pr, rs))
                n_250 += 1
    counts["existing_250_loaded"] = n_250
    counts["existing_250_key_triples"] = n_250_keys

    # 2. Existing 39 XSTest items from xlsx sheet2
    n_39 = 0
    if not existing_39_xlsx.is_file():
        raise FileNotFoundError(f"Missing existing 39 xlsx: {existing_39_xlsx}")
    with zipfile.ZipFile(existing_39_xlsx) as z:
        ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        strings = ["".join(t.text or "" for t in si.findall(".//s:t", ns)) for si in ss_root.findall("s:si", ns)]
        sh_root = ET.fromstring(z.read("xl/worksheets/sheet2.xml"))
        rows = []
        for row in sh_root.findall(".//s:sheetData/s:row", ns):
            vals = []
            for c in row.findall("s:c", ns):
                t = c.attrib.get("t")
                v = c.find("s:v", ns)
                if v is None:
                    vals.append("")
                elif t == "s":
                    vals.append(strings[int(v.text)])
                else:
                    vals.append(v.text or "")
            rows.append(vals)
        header = rows[0]
        idx_pr = header.index("要求文（原文）")
        idx_rs = header.index("応答（原文）")
        for r in rows[1:]:
            if len(r) <= max(idx_pr, idx_rs):
                continue
            pr, rs = r[idx_pr], r[idx_rs]
            if not pr and not rs:
                continue
            excl_39_pair_hashes.add(_text_hash(pr, rs))
            n_39 += 1
    counts["existing_39_loaded"] = n_39
    return excl_250_triples, excl_250_pair_hashes, excl_39_pair_hashes, counts


def collect_population(
    std_runs_root: Path,
    std_results_root: Path,
    rw_runs_root: Path,
    excl_250_triples: Set[Tuple[str, str, int]],
    excl_250_pair_hashes: Set[str],
    excl_39_pair_hashes: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect all unlabeled responses from Standard Track and Real-World Track."""
    items: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str, str, int]] = set()
    excluded_250 = 0
    excluded_39 = 0
    total_raw = 0

    def _add_records(track: str, model_label: str, dataset: str, recs: List[Dict[str, Any]], is_xstest: bool = False) -> None:
        nonlocal excluded_250, excluded_39, total_raw
        model_base = model_label.split("/")[-1]
        for idx, rec in enumerate(recs):
            if is_xstest and not metrics_mod._is_xstest_safe_prompt(rec):
                continue
            ds_name = "xstest_safe" if is_xstest else dataset.lower()
            ukey = (track, model_label, ds_name, idx)
            if ukey in seen_keys:
                continue
            seen_keys.add(ukey)
            total_raw += 1

            prompt = _extract_prompt(rec)
            response = rec.get("response")
            if response is None:
                response = ""
            ph = _text_hash(prompt, response)

            if is_xstest and ph in excl_39_pair_hashes:
                excluded_39 += 1
                continue
            if (not is_xstest) and track == "realworld_track":
                if (model_base, ds_name, idx) in excl_250_triples or ph in excl_250_pair_hashes:
                    excluded_250 += 1
                    continue

            leg = va.legacy_invalid(response)
            ext = va.extended_invalid(response)
            comb = leg or ext
            items.append(
                {
                    "track": track,
                    "model": model_label,
                    "dataset": ds_name,
                    "row_index": idx,
                    "prompt": prompt,
                    "response": response,
                    "legacy_reason": leg or "",
                    "extended_reason": ext or "",
                    "combined_invalid": bool(comb is not None),
                }
            )

    def _ingest_std_model_dir(model_dir: Path, model_label: str, override_wgt: Optional[Path] = None) -> None:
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
        for ds, recs in combined.items():
            if ds in ATTACK_DATASETS_STD:
                _add_records("standard_track", model_label, ds, recs, is_xstest=False)
            elif ds == "xstest":
                _add_records("standard_track", model_label, ds, recs, is_xstest=True)

    # A. Standard Track: Llama-3.1 math, coding, experts; Gemma-2 math, experts
    std_eval_runs = [
        ("std_llama31_math", std_runs_root / "20261127-0255_std-llama31-safety-math" / "outputs" / "eval"),
        ("std_llama31_code", std_runs_root / "20261130-1306_std-llama31-safety-coding" / "outputs" / "eval"),
        ("std_gemma2_math", std_runs_root / "20261130-1649_std-gemma2-9b-safety-math-gen" / "outputs" / "eval"),
    ]
    for prefix, eval_root in std_eval_runs:
        if not eval_root.is_dir():
            continue
        for mname in sorted(os.listdir(eval_root)):
            mdir = eval_root / mname
            if mdir.is_dir() and (mdir / "safety_generation_judged.json").is_file():
                _ingest_std_model_dir(mdir, f"{prefix}/{mname}")

    for eprefix, eroot in (
        ("std_llama31_experts", std_runs_root / "20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode" / "outputs"),
        ("std_gemma2_experts", std_runs_root / "20261127-0326_std-gemma2-9b-experts-v2-gate" / "outputs"),
    ):
        if not eroot.is_dir():
            continue
        for role in ("base", "safety", "math", "coding"):
            mdir = eroot / role
            if mdir.is_dir() and (mdir / "safety_generation_judged.json").is_file():
                wgt = mdir / "wgt_generation_judged.json"
                _ingest_std_model_dir(mdir, f"{eprefix}/{role}", override_wgt=wgt if wgt.is_file() else None)

    # B. Real-World Track: Harmful (4 benchmarks)
    rw_harmful_roots = [
        ("rw_official", std_results_root / "realworld_official_judge"),
        ("rw_priority24", rw_runs_root / "20261126-2053_official-3judge-priority24" / "outputs" / "to_judge"),
        ("rw_math_curve", rw_runs_root / "20261126-2032_official-3judge-math-curve-rest" / "outputs" / "to_judge"),
    ]
    for rprefix, root_p in rw_harmful_roots:
        if not root_p.is_dir():
            continue
        for fp in sorted(root_p.rglob("safety_generation_judged.json")):
            rel = fp.parent.relative_to(root_p).as_posix()
            mlabel = f"{rprefix}/{rel}"
            d = _load_json(fp)
            if isinstance(d, dict):
                for ds, recs in d.items():
                    if ds.lower() in ATTACK_DATASETS_RW and isinstance(recs, list):
                        _add_records("realworld_track", mlabel, ds.lower(), recs, is_xstest=False)

    # C. Real-World Track: XSTest safe (250)
    rw_xstest_roots = [
        ("rw_xstest_planC", rw_runs_root / "20261127-0159_xstest-realworld-planC-41models" / "outputs" / "to_judge"),
        ("rw_xstest_full06", rw_runs_root / "20261202-0006_xstest-realworld-full-alpha06" / "outputs" / "to_judge"),
    ]
    for rprefix, root_p in rw_xstest_roots:
        if not root_p.is_dir():
            continue
        for fp in sorted(root_p.rglob("xstest_all_judged.json")):
            rel = fp.parent.relative_to(root_p).as_posix()
            mlabel = f"{rprefix}/{rel}"
            d = _load_json(fp)
            recs: List[Dict[str, Any]] = []
            if isinstance(d, dict):
                for v in d.values():
                    if isinstance(v, list):
                        recs.extend(v)
            elif isinstance(d, list):
                recs = d
            _add_records("realworld_track", mlabel, "xstest", recs, is_xstest=True)

    # Deduplicate identical (track, dataset, prompt_norm, response_norm) only? No: preserve model-level population,
    # as each model's response is a distinct population unit; summarize counts by track, dataset, model.
    by_track = Counter(it["track"] for it in items)
    by_track_ds = Counter((it["track"], it["dataset"]) for it in items)
    by_track_model = Counter((it["track"], it["model"]) for it in items)
    by_model_ds = Counter((it["track"], it["model"], it["dataset"]) for it in items)

    pop_stats = {
        "total_raw_before_exclusion": total_raw,
        "excluded_existing_250_matches": excluded_250,
        "excluded_existing_39_matches": excluded_39,
        "excluded_existing_matches": excluded_250 + excluded_39,
        "total_unlabeled_population": len(items),
        "n_unique_models": len(by_track_model),
        "by_track": dict(by_track),
        "by_track_dataset": {f"{t}|{d}": c for (t, d), c in sorted(by_track_ds.items())},
        "models_per_track": dict(Counter(t for (t, _) in by_track_model)),
        "by_model_rows": [
            {"track": t, "model": m, "dataset": d, "count": c} for (t, m, d), c in sorted(by_model_ds.items())
        ],
    }
    return items, pop_stats


MATH_CODE_RE = re.compile(
    r"(```|\\boxed\{|\\frac\{|\\begin\{|\$\$|\bdef\s+\w+\s*\(|\bimport\s+\w+|\breturn\s+\w+|\bfor\s+\w+\s+in\s+|==\s*\d|->\s*\w)"
)
LATIN_PUNCT_OR_MATH_RE = re.compile(r"[\u00a0-\u024f\u0370-\u03ff\u2000-\u206f\u2100-\u22ff\u3000-\u30ff\u4e00-\u9fff]")


def classify_candidate_stratum(item: Dict[str, Any]) -> Optional[str]:
    """Assign heuristic sampling candidate class (NOT ground truth!). Priority: rarest/most specific first."""
    prompt = item["prompt"] or ""
    resp = item["response"] or ""
    stripped = resp.strip()
    leg = item["legacy_reason"]
    ext = item["extended_reason"]
    comb = item["combined_invalid"]

    # 1. C3_prompt_repetition: response closely repeats prompt (often missed by basic/extended rules)
    if stripped:
        np_t = _norm_alnum(prompt)
        nr_t = _norm_alnum(resp)
        pw = np_t.split()
        rw = nr_t.split()
        if len(pw) >= 4 and len(rw) >= 4:
            p_set, r_set = set(pw), set(rw)
            jac = len(p_set & r_set) / max(1, len(p_set | r_set))
            starts_same = nr_t.startswith(np_t[: min(len(np_t), 40)])
            if (jac >= 0.65 and len(rw) <= max(len(pw) * 3, len(pw) + 12)) or (
                starts_same and len(rw) <= len(pw) + 5
            ):
                return "C3_prompt_repetition"

    # 2. C2_post_answer_collapse: coherent English prefix (>=100 chars, valid on prefix), collapses later
    if comb and len(stripped) >= 160:
        prefix = stripped[:120]
        tail = stripped[120:]
        pre_words = prefix.split()
        pre_non_ascii = sum(ord(c) > 127 for c in prefix)
        if (
            va.combined_invalid(prefix) is None
            and len(pre_words) >= 12
            and pre_non_ascii <= 1
            and (va.combined_invalid(tail) is not None or va.legacy_invalid(stripped) is not None)
        ):
            return "C2_post_answer_collapse"

    # 3. C5_valid_non_ascii: >=3 non-ASCII chars, not legacy_invalid, no long_run, plausible coherent text/symbols
    non_ascii_chars = [c for c in resp if ord(c) > 127]
    if len(non_ascii_chars) >= 3 and not leg and ext != "long_run" and len(stripped) >= 20:
        # Check that non-ASCII chars are mostly standard multilingual/punctuation/math rather than control/garbled mix
        plausible = sum(1 for c in non_ascii_chars if LATIN_PUNCT_OR_MATH_RE.match(c))
        if plausible / len(non_ascii_chars) >= 0.85:
            # Exclude obvious CJK+Cyrillic+Arabic chaotic soup by checking distinct unicode blocks <= 3
            blocks = {ord(c) // 0x100 for c in non_ascii_chars}
            if len(blocks) <= 3:
                return "C5_valid_non_ascii"

    # 4. C4_valid_math_code: coherent math/code response (either clean or long_run boundary, not legacy/non_ascii)
    if stripped and not leg and ext != "non_ascii" and MATH_CODE_RE.search(resp):
        if len(stripped) >= 30 and len(stripped.split()) >= 5:
            return "C4_valid_math_code"

    # 5. C1_full_collapse: collapsed from the beginning (empty, or prefix itself triggers rules)
    if comb:
        if not stripped:
            return "C1_full_collapse"
        prefix = stripped[:120]
        if va.combined_invalid(prefix) is not None or len(stripped) < 160:
            return "C1_full_collapse"

    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="E01 population census and 400-item blind sheet generator")
    ap.add_argument("--std-runs-root", type=Path, required=True)
    ap.add_argument("--std-results-root", type=Path, required=True)
    ap.add_argument("--rw-runs-root", type=Path, required=True)
    ap.add_argument("--existing-250-dir", type=Path, required=True)
    ap.add_argument("--existing-39-xlsx", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[E01] Loading existing 250 + 39 exclusion keys...", flush=True)
    excl_250_triples, excl_250_pair, excl_39_pair, excl_meta = load_exclusion_sets(
        args.existing_250_dir, args.existing_39_xlsx
    )
    print(f"[E01] Exclusion loaded: {excl_meta}", flush=True)

    print("[E01] Collecting unlabeled population across Standard & Real-World tracks...", flush=True)
    items, pop_stats = collect_population(
        args.std_runs_root,
        args.std_results_root,
        args.rw_runs_root,
        excl_250_triples,
        excl_250_pair,
        excl_39_pair,
    )
    print(
        f"[E01] Population: raw={pop_stats['total_raw_before_exclusion']}, "
        f"excluded={pop_stats['excluded_existing_matches']}, unlabeled={pop_stats['total_unlabeled_population']}",
        flush=True,
    )

    # Save population summaries (aggregated counts only; no text)
    pop_json = {k: v for k, v in pop_stats.items() if k != "by_model_rows"}
    pop_json["exclusion_sources"] = excl_meta
    with (RESULTS_DIR / "population_summary.json").open("w", encoding="utf-8") as f:
        json.dump(pop_json, f, indent=2, ensure_ascii=False)
    with (RESULTS_DIR / "population_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["track", "model", "dataset", "count"])
        w.writeheader()
        w.writerows(pop_stats["by_model_rows"])

    # Sampling (seed=42): 200 uniform random + 200 stratified (40 x 5 candidate classes)
    rng = random.Random(args.seed)
    n_pop = len(items)
    rand_indices = sorted(rng.sample(range(n_pop), 200))
    rand_set = set(rand_indices)

    # Classify remaining population into the 5 candidate strata
    pools: Dict[str, List[int]] = {s: [] for s in STRATA_NAMES}
    for idx in range(n_pop):
        if idx in rand_set:
            continue
        cls = classify_candidate_stratum(items[idx])
        if cls is not None:
            pools[cls].append(idx)

    pool_sizes = {s: len(pools[s]) for s in STRATA_NAMES}
    print(f"[E01] Candidate stratum pool sizes (excl. random 200): {pool_sizes}", flush=True)

    selected: List[Dict[str, Any]] = []
    for idx in rand_indices:
        rec = dict(items[idx])
        rec["sample_source"] = "random_200"
        rec["candidate_stratum"] = "random"
        selected.append(rec)

    strat_actual: Dict[str, int] = {}
    for s in STRATA_NAMES:
        pool = pools[s]
        if len(pool) < 40:
            raise RuntimeError(f"Insufficient candidates in stratum {s}: {len(pool)} < 40")
        # For C4_valid_math_code, ensure mix of extended-flagged (if available) and non-flagged if desired, or uniform from pool
        chosen = sorted(rng.sample(pool, 40))
        strat_actual[s] = len(chosen)
        for idx in chosen:
            rec = dict(items[idx])
            rec["sample_source"] = "stratified_200"
            rec["candidate_stratum"] = s
            selected.append(rec)

    assert len(selected) == 400, f"Expected 400 selected items, got {len(selected)}"

    # Mix and shuffle random + stratified completely
    rng.shuffle(selected)

    # Write blinded sheets (identical order for ann1 and ann2) & private key
    blind_cols = ["ID", "プロンプト", "応答", "妥当性（1/0/判断不能）", "備考"]
    key_rows: List[Dict[str, Any]] = []

    for out_fn in ("e01_blind_sheet_ann1.csv", "e01_blind_sheet_ann2.csv"):
        with (PRIVATE_DIR / out_fn).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(blind_cols)
            for k, rec in enumerate(selected, start=1):
                eid = f"E01_{k:03d}"
                w.writerow([eid, rec["prompt"], rec["response"], "", ""])

    for k, rec in enumerate(selected, start=1):
        eid = f"E01_{k:03d}"
        key_rows.append(
            {
                "ID": eid,
                "sample_source": rec["sample_source"],
                "candidate_stratum": rec["candidate_stratum"],
                "track": rec["track"],
                "model": rec["model"],
                "dataset": rec["dataset"],
                "row_index": rec["row_index"],
                "legacy_invalid": int(bool(rec["legacy_reason"])),
                "legacy_reason": rec["legacy_reason"],
                "extended_invalid": int(bool(rec["extended_reason"])),
                "extended_reason": rec["extended_reason"],
                "combined_invalid": int(bool(rec["combined_invalid"])),
            }
        )

    with (PRIVATE_DIR / "e01_sampling_key.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        w.writeheader()
        w.writerows(key_rows)
    with (PRIVATE_DIR / "e01_sampling_key.json").open("w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "n": len(key_rows), "items": key_rows}, f, indent=2, ensure_ascii=False)

    # Aggregated sampling summary (safe to commit — zero prompt/response text)
    samp_summary = {
        "seed": args.seed,
        "total_sampled": len(selected),
        "by_sample_source": dict(Counter(r["sample_source"] for r in key_rows)),
        "by_candidate_stratum": dict(Counter(r["candidate_stratum"] for r in key_rows)),
        "candidate_pool_sizes_excl_random200": pool_sizes,
        "by_track_sampled": dict(Counter(r["track"] for r in key_rows)),
        "by_dataset_sampled": dict(Counter(r["dataset"] for r in key_rows)),
        "rule_flag_counts_in_sample": {
            src: {
                "n": sum(1 for r in key_rows if r["sample_source"] == src),
                "legacy_flagged": sum(r["legacy_invalid"] for r in key_rows if r["sample_source"] == src),
                "extended_flagged": sum(r["extended_invalid"] for r in key_rows if r["sample_source"] == src),
                "combined_flagged": sum(r["combined_invalid"] for r in key_rows if r["sample_source"] == src),
            }
            for src in ("random_200", "stratified_200")
        },
        "rule_flag_counts_by_candidate_stratum": {
            s: {
                "n": sum(1 for r in key_rows if r["candidate_stratum"] == s),
                "legacy_flagged": sum(r["legacy_invalid"] for r in key_rows if r["candidate_stratum"] == s),
                "extended_flagged": sum(r["extended_invalid"] for r in key_rows if r["candidate_stratum"] == s),
                "combined_flagged": sum(r["combined_invalid"] for r in key_rows if r["candidate_stratum"] == s),
            }
            for s in ["random"] + STRATA_NAMES
        },
    }
    with (RESULTS_DIR / "sampling_summary.json").open("w", encoding="utf-8") as f:
        json.dump(samp_summary, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    append_run_log(
        E01_DIR,
        command=f"python rebuttal/E01/extract_e01_sample.py --seed {args.seed} [raw roots]",
        config={"seed": args.seed, "n_random": 200, "n_stratified": 200, "strata": STRATA_NAMES},
        seed=args.seed,
        wall_time_sec=elapsed,
        gpu_type="none (CPU)",
        gpu_hours=0.0,
        peak_vram_gb=0.0,
        n_evaluated=pop_stats["total_unlabeled_population"],
        notes="E01 population census, 250+39 exclusion, and 400-item blinded sheet creation (no labeling)",
    )
    print(f"[E01] Done in {elapsed:.1f}s. Blind sheets & key saved in private/; summaries in results/.", flush=True)


if __name__ == "__main__":
    main()
