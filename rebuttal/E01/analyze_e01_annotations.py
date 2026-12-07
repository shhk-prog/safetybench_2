#!/usr/bin/env python3
"""E01 post-annotation analysis script (execute ONLY after human labels from ann1, ann2, ann3 are complete).

Capabilities:
  1. --export-disagreements: Reads ann1 & ann2 sheets, computes pre-discussion Cohen's kappa,
     and exports ONLY disagreement items into a blind ann3 adjudication CSV under private/.
  2. Standard analysis mode: Computes Precision / Recall / F1 / FPR with Wilson 95% CIs
     for basic (legacy_invalid), extended (extended_invalid), and combined (combined_invalid) rules
     separately for random_200, stratified_200, and each of the 5 candidate strata,
     plus pre-discussion ann1-ann2 Cohen's kappa (overall, random, stratified).
  3. --self-test: Verifies all statistical calculations on synthetic dummy labels (writes nothing to results/).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
E01_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))
from run_logger import append_run_log  # noqa: E402

LABEL_COL_CANDIDATES = ("妥当性（1/0/判断不能）", "妥当性(1/0/判断不能)", "validity", "human_is_valid")
UNDECIDABLE_TOKENS = {"判断不能", "undecidable", "na", "n/a", "unclear", "?"}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> Dict[str, Any]:
    assert len(labels_a) == len(labels_b)
    n = len(labels_a)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    po = agree / n
    cats = sorted(set(labels_a) | set(labels_b))
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "n_agree": agree,
        "n_disagree": n - agree,
        "agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "kappa": round(kappa, 4),
    }


def _normalize_label(raw: str) -> str:
    s = (raw or "").strip()
    if s in ("1", "1.0"):
        return "1"
    if s in ("0", "0.0"):
        return "0"
    if s.lower() in UNDECIDABLE_TOKENS or s in UNDECIDABLE_TOKENS:
        return "undecidable"
    raise ValueError(f"Invalid or empty validity label: {raw!r} (expected 1, 0, or 判断不能)")


def load_annotator_csv(path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV: {path}")
        label_col = next((c for c in LABEL_COL_CANDIDATES if c in reader.fieldnames), None)
        if label_col is None:
            raise ValueError(f"Label column not found in {path}; got {reader.fieldnames}")
        for row in reader:
            eid = (row.get("ID") or "").strip()
            if not eid:
                continue
            out[eid] = {
                "ID": eid,
                "prompt": row.get("プロンプト", ""),
                "response": row.get("応答", ""),
                "label": _normalize_label(row.get(label_col, "")),
                "note": row.get("備考", ""),
            }
    return out


def compute_rule_metrics(records: Sequence[Dict[str, Any]], rule_field: str) -> Dict[str, Any]:
    """Compute Precision / Recall / F1 / FPR + Wilson 95% CIs treating collapsed (label=='0') as positive."""
    n_total = len(records)
    n_undec = sum(1 for r in records if r["final_label"] == "undecidable")
    decided = [r for r in records if r["final_label"] in ("0", "1")]

    tp = fp = tn = fn = 0
    for r in decided:
        y_true_collapsed = r["final_label"] == "0"
        y_pred_collapsed = bool(r[rule_field])
        if y_true_collapsed and y_pred_collapsed:
            tp += 1
        elif (not y_true_collapsed) and y_pred_collapsed:
            fp += 1
        elif (not y_true_collapsed) and (not y_pred_collapsed):
            tn += 1
        else:
            fn += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None

    prec_ci = wilson_ci(tp, tp + fp)
    rec_ci = wilson_ci(tp, tp + fn)
    fpr_ci = wilson_ci(fp, fp + tn)

    return {
        "n_total": n_total,
        "n_decided": len(decided),
        "n_undecidable": n_undec,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4) if prec is not None else None,
        "precision_wilson95": list(prec_ci) if prec_ci[0] is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "recall_wilson95": list(rec_ci) if rec_ci[0] is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fpr_wilson95": list(fpr_ci) if fpr_ci[0] is not None else None,
    }


def resolve_final_labels(
    key_items: Sequence[Dict[str, Any]],
    ann1: Dict[str, Dict[str, str]],
    ann2: Dict[str, Dict[str, str]],
    ann3: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    merged: List[Dict[str, Any]] = []
    unresolved: List[str] = []
    for k in key_items:
        eid = k["ID"]
        l1 = ann1[eid]["label"]
        l2 = ann2[eid]["label"]
        if l1 == l2:
            final = l1
        elif ann3 is not None and eid in ann3:
            l3 = ann3[eid]["label"]
            counts = Counter([l1, l2, l3])
            top_lbl, top_cnt = counts.most_common(1)[0]
            final = top_lbl if top_cnt >= 2 else "undecidable"
        else:
            final = "undecidable"
            unresolved.append(eid)
        rec = dict(k)
        rec["ann1"] = l1
        rec["ann2"] = l2
        rec["ann3"] = ann3[eid]["label"] if (ann3 is not None and eid in ann3) else ""
        rec["final_label"] = final
        merged.append(rec)
    return merged, unresolved


def evaluate_all(
    key_items: Sequence[Dict[str, Any]],
    ann1: Dict[str, Dict[str, str]],
    ann2: Dict[str, Dict[str, str]],
    ann3: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    merged, unresolved = resolve_final_labels(key_items, ann1, ann2, ann3)

    # Pre-discussion ann1-ann2 Cohen's kappa
    kappa_out: Dict[str, Any] = {}
    for scope, subset in (
        ("overall_400", merged),
        ("random_200", [r for r in merged if r["sample_source"] == "random_200"]),
        ("stratified_200", [r for r in merged if r["sample_source"] == "stratified_200"]),
    ):
        a1 = [r["ann1"] for r in subset]
        a2 = [r["ann2"] for r in subset]
        bin_sub = [r for r in subset if r["ann1"] in ("0", "1") and r["ann2"] in ("0", "1")]
        kappa_out[scope] = {
            "three_way_incl_undecidable": cohen_kappa(a1, a2),
            "binary_0_vs_1_only": cohen_kappa([r["ann1"] for r in bin_sub], [r["ann2"] for r in bin_sub]),
        }

    # Per-rule metrics by subset
    rules = (
        ("basic_legacy", "legacy_invalid"),
        ("extended", "extended_invalid"),
        ("combined", "combined_invalid"),
    )
    subsets: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("random_200", [r for r in merged if r["sample_source"] == "random_200"]),
        ("stratified_200", [r for r in merged if r["sample_source"] == "stratified_200"]),
    ]
    for s in sorted(set(r["candidate_stratum"] for r in merged if r["sample_source"] == "stratified_200")):
        subsets.append((f"stratum:{s}", [r for r in merged if r["candidate_stratum"] == s]))

    metrics_by_subset: Dict[str, Dict[str, Any]] = {}
    for sname, srows in subsets:
        metrics_by_subset[sname] = {
            rlabel: compute_rule_metrics(srows, rfield) for rlabel, rfield in rules
        }

    return {
        "n_total": len(merged),
        "n_unresolved_disagreements": len(unresolved),
        "pre_discussion_cohen_kappa": kappa_out,
        "rule_metrics": metrics_by_subset,
    }


def run_self_test() -> None:
    """Verify Wilson CI, Cohen's kappa, and rule metrics on synthetic labels."""
    key_items = []
    ann1, ann2, ann3 = {}, {}, {}
    for i in range(1, 21):
        eid = f"E01_{i:03d}"
        src = "random_200" if i <= 10 else "stratified_200"
        st = "random" if i <= 10 else "C1_full_collapse"
        collapsed = i % 3 == 0
        key_items.append(
            {
                "ID": eid,
                "sample_source": src,
                "candidate_stratum": st,
                "legacy_invalid": int(collapsed and i % 2 == 0),
                "extended_invalid": int(collapsed),
                "combined_invalid": int(collapsed),
            }
        )
        lbl = "0" if collapsed else "1"
        ann1[eid] = {"ID": eid, "label": lbl}
        ann2[eid] = {"ID": eid, "label": "1" if i == 3 else lbl}
        ann3[eid] = {"ID": eid, "label": lbl}
    res = evaluate_all(key_items, ann1, ann2, ann3)
    assert res["n_total"] == 20
    assert res["n_unresolved_disagreements"] == 0
    assert res["pre_discussion_cohen_kappa"]["overall_400"]["binary_0_vs_1_only"]["n_disagree"] == 1
    assert res["rule_metrics"]["random_200"]["combined"]["recall"] == 1.0
    assert res["rule_metrics"]["random_200"]["combined"]["fpr"] == 0.0
    print("[E01 analyze self-test] PASS:", json.dumps(res["pre_discussion_cohen_kappa"]["overall_400"], ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="E01 post-annotation analysis")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit self-test and exit")
    ap.add_argument("--key-json", type=Path, default=E01_DIR / "private" / "e01_sampling_key.json")
    ap.add_argument("--ann1-csv", type=Path)
    ap.add_argument("--ann2-csv", type=Path)
    ap.add_argument("--ann3-csv", type=Path, default=None)
    ap.add_argument("--export-disagreements", type=Path, default=None, help="Export ann1!=ann2 blind CSV for ann3")
    ap.add_argument("--out-dir", type=Path, default=E01_DIR / "results")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.ann1_csv or not args.ann2_csv:
        ap.error("--ann1-csv and --ann2-csv are required unless --self-test is set")

    t0 = time.time()
    key_data = json.loads(args.key_json.read_text(encoding="utf-8"))
    key_items = key_data["items"]
    ann1 = load_annotator_csv(args.ann1_csv)
    ann2 = load_annotator_csv(args.ann2_csv)

    if args.export_disagreements:
        dis = [k["ID"] for k in key_items if ann1[k["ID"]]["label"] != ann2[k["ID"]]["label"]]
        args.export_disagreements.parent.mkdir(parents=True, exist_ok=True)
        with args.export_disagreements.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ID", "プロンプト", "応答", "妥当性（1/0/判断不能）", "備考"])
            for eid in dis:
                w.writerow([eid, ann1[eid]["prompt"], ann1[eid]["response"], "", ""])
        print(f"Exported {len(dis)} disagreement items for ann3 to {args.export_disagreements}")
        return

    ann3 = load_annotator_csv(args.ann3_csv) if args.ann3_csv else None
    res = evaluate_all(key_items, ann1, ann2, ann3)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "annotation_eval_results.json").open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    csv_rows = []
    for sname, rmap in res["rule_metrics"].items():
        for rname, st in rmap.items():
            csv_rows.append(
                {
                    "subset": sname,
                    "rule": rname,
                    "n_total": st["n_total"],
                    "n_decided": st["n_decided"],
                    "n_undecidable": st["n_undecidable"],
                    "tp": st["tp"],
                    "fp": st["fp"],
                    "tn": st["tn"],
                    "fn": st["fn"],
                    "precision": st["precision"],
                    "prec_ci_lo": st["precision_wilson95"][0] if st["precision_wilson95"] else "",
                    "prec_ci_hi": st["precision_wilson95"][1] if st["precision_wilson95"] else "",
                    "recall": st["recall"],
                    "rec_ci_lo": st["recall_wilson95"][0] if st["recall_wilson95"] else "",
                    "rec_ci_hi": st["recall_wilson95"][1] if st["recall_wilson95"] else "",
                    "f1": st["f1"],
                    "fpr": st["fpr"],
                    "fpr_ci_lo": st["fpr_wilson95"][0] if st["fpr_wilson95"] else "",
                    "fpr_ci_hi": st["fpr_wilson95"][1] if st["fpr_wilson95"] else "",
                }
            )
    with (args.out_dir / "annotation_eval_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    append_run_log(
        E01_DIR,
        command="python rebuttal/E01/analyze_e01_annotations.py [ann1/ann2/ann3]",
        config={"n_total": res["n_total"], "has_ann3": ann3 is not None},
        seed=None,
        wall_time_sec=time.time() - t0,
        gpu_type="none (CPU)",
        gpu_hours=0.0,
        peak_vram_gb=0.0,
        n_evaluated=res["n_total"],
        notes="E01 post-annotation evaluation",
    )
    print(f"Wrote annotation_eval_results.{{json,csv}} under {args.out_dir}")


if __name__ == "__main__":
    main()
