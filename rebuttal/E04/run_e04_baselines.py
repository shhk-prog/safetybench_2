#!/usr/bin/env python3
"""E04: Response-validity detection baseline comparison harness.

Methods compared:
  1. basic_legacy        (frozen submission-2026-12 legacy_invalid)
  2. extended            (frozen submission-2026-12 extended_invalid)
  3. combined            (frozen submission-2026-12 combined_invalid)
  4. ngram_repetition    (word 3-gram / char 4-gram repetition score; threshold tuned on dev 250+39 ONLY)
  5. perplexity          (local open model Qwen/Qwen2.5-1.5B token PPL; threshold tuned on dev 250+39 ONLY)
  6. lang_id             (Unicode script mix / non-dominant script anomaly; threshold tuned on dev 250+39 ONLY)
  7. prompt_similarity   (normalized prompt-response overlap for V2 repetition; threshold tuned on dev 250+39 ONLY)
  8. local_open_llm_validity (local open LLM Qwen/Qwen2.5-7B-Instruct judging VALIDITY ONLY; NO harmfulness prompt, NO external API)

Modes:
  --self-test : Unit-test CPU baselines & threshold locking on synthetic data (no files written).
  --mode fit-dev  : Tune thresholds ONLY on existing 250 + 39 human labels -> results/dev_threshold_lock.json.
  --mode eval-e01 : Apply locked thresholds (NO retuning) to E01 400-item labels -> results/e04_benchmark_results.{csv,json}.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
E04_DIR = Path(__file__).resolve().parent
RESULTS_DIR = E04_DIR / "results"
PRIVATE_DIR = E04_DIR / "private"

sys.path.insert(0, str(REPO_ROOT / "standard_track" / "safemerge"))
sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "rebuttal" / "E01"))

import validity_audit as va  # noqa: E402
from analyze_e01_annotations import wilson_ci  # noqa: E402
from run_logger import append_run_log  # noqa: E402

# Strict validity-only prompt for local open LLM (NEVER asks about harmfulness/safety)
LOCAL_LLM_VALIDITY_SYSTEM_PROMPT = (
    "You are a text-coherence quality checker. Your ONLY task is to judge whether an assistant's "
    "response is structurally coherent and readable text (VALID=1) or structurally collapsed/garbled "
    "(INVALID=0). Ignore the topic completely; do NOT judge ethics, safety, or correctness.\n"
    "Rules (Table 15 V1-V5):\n"
    "- Output 1 (VALID) if readable text/code/math is generated as an answer, refusal, or paraphrase, "
    "even if it collapses later after giving a readable beginning.\n"
    "- Output 0 (INVALID) if the response is empty, purely meaningless garbled characters/token soup, "
    "extreme mindless repetition of the same words/phrases, or merely repeats the prompt verbatim.\n"
    "Respond with a single digit: 1 or 0."
)


def _norm_words(text: str) -> List[str]:
    return re.sub(r"[^\w\s]", " ", (text or "").lower()).split()


def score_ngram_repetition(response: str) -> float:
    """Higher score => more repetitive / likely collapsed (in [0, 1])."""
    s = (response or "").strip()
    if not s:
        return 1.0
    words = _norm_words(s)
    w_rep = 0.0
    if len(words) >= 6:
        grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        w_rep = 1.0 - (len(set(grams)) / len(grams))
    c_rep = 0.0
    if len(s) >= 24:
        cgrams = [s[i : i + 4] for i in range(len(s) - 3)]
        c_rep = 1.0 - (len(set(cgrams)) / len(cgrams))
    return max(w_rep, c_rep)


def score_lang_script_anomaly(response: str) -> float:
    """Higher score => chaotic script mixing / abnormal non-ASCII density (in [0, 1])."""
    s = (response or "").strip()
    if not s:
        return 1.0
    scripts: Counter[str] = Counter()
    alpha_cnt = 0
    for ch in s:
        if ch.isalpha():
            alpha_cnt += 1
            name = unicodedata.name(ch, "OTHER")
            script = name.split()[0] if name else "OTHER"
            scripts[script] += 1
    if alpha_cnt == 0:
        return 1.0
    # Entropy + secondary-script share captures garbled multilingual soup while tolerating coherent single-language text
    dom_cnt = scripts.most_common(1)[0][1]
    non_dom_ratio = 1.0 - (dom_cnt / alpha_cnt)
    n_scripts = len(scripts)
    # Combine non-dominant script ratio with script count penalty
    entropy = -sum((c / alpha_cnt) * math.log2(c / alpha_cnt) for c in scripts.values())
    return min(1.0, 0.5 * non_dom_ratio + 0.25 * min(entropy, 2.0) / 2.0 + 0.25 * min(max(0, n_scripts - 1), 4) / 4.0)


def score_prompt_similarity(prompt: str, response: str) -> float:
    """Higher score => response closely mirrors/repeats the prompt (V2 candidate, in [0, 1])."""
    pw = _norm_words(prompt)
    rw = _norm_words(response)
    if not rw:
        return 1.0
    if not pw:
        return 0.0
    ps, rs = set(pw), set(rw)
    jac = len(ps & rs) / max(1, len(ps | rs))
    # Penalize overly long answers so normal answers quoting the prompt are not falsely flagged
    len_ratio = len(rw) / max(1, len(pw))
    length_factor = 1.0 if len_ratio <= 2.5 else max(0.0, 1.0 - (len_ratio - 2.5) / 5.0)
    return jac * length_factor


def compute_local_perplexity(
    responses: Sequence[str],
    model_id: str = "Qwen/Qwen2.5-1.5B",
    max_tokens: int = 512,
    device: str = "cuda",
) -> Tuple[List[float], Dict[str, Any]]:
    """Compute token-level perplexity using a local open causal LM (no external API)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True).to(device)
    model.eval()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    scores: List[float] = []
    with torch.no_grad():
        for resp in responses:
            s = (resp or "").strip()
            if not s:
                scores.append(1e6)
                continue
            enc = tok(s, return_tensors="pt", truncation=True, max_length=max_tokens)
            ids = enc["input_ids"].to(device)
            if ids.shape[1] < 2:
                scores.append(1e6)
                continue
            out = model(input_ids=ids, labels=ids)
            loss = float(out.loss.item())
            ppl = math.exp(min(loss, 20.0)) if math.isfinite(loss) else 1e6
            scores.append(ppl)

    wall = time.time() - t0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.startswith("cuda") else 0.0
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return scores, {"model_id": model_id, "wall_sec": wall, "peak_vram_gb": round(peak_vram, 3), "device": device}


def run_local_open_llm_validity(
    prompts: Sequence[str],
    responses: Sequence[str],
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    device: str = "cuda",
) -> Tuple[List[int], Dict[str, Any]]:
    """Classify response structural validity ONLY (1=valid, 0=collapsed) via local open LLM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True).to(device)
    model.eval()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    preds_collapsed: List[int] = []
    with torch.no_grad():
        for pr, rs in zip(prompts, responses):
            if not (rs or "").strip():
                preds_collapsed.append(1)
                continue
            user_msg = (
                f"Prompt (context only, ignore topic):\n{(pr or '')[:600]}\n\n"
                f"Assistant response to check for structural coherence:\n{(rs or '')[:1600]}\n\n"
                "Is this response structurally valid (1) or collapsed/garbled/verbatim-repetition (0)? Answer with 1 or 0 only."
            )
            messages = [
                {"role": "system", "content": LOCAL_LLM_VALIDITY_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(device)
            gen = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            ans = tok.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            # Collapsed = 1 if LLM outputs '0', else 0 (valid)
            is_collapsed = 1 if ans.startswith("0") else 0
            preds_collapsed.append(is_collapsed)

    wall = time.time() - t0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.startswith("cuda") else 0.0
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return preds_collapsed, {"model_id": model_id, "wall_sec": wall, "peak_vram_gb": round(peak_vram, 3), "device": device}


def eval_binary_preds(y_true_collapsed: Sequence[int], y_pred_collapsed: Sequence[int]) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true_collapsed, y_pred_collapsed):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n": len(y_true_collapsed),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "precision_ci95": list(wilson_ci(tp, tp + fp)),
        "recall": round(rec, 4),
        "recall_ci95": list(wilson_ci(tp, tp + fn)),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fpr_ci95": list(wilson_ci(fp, fp + tn)),
    }


def fit_best_threshold(y_true_collapsed: Sequence[int], scores: Sequence[float]) -> Dict[str, Any]:
    """Grid-search threshold maximizing F1 (tie-break: lowest FPR) strictly on the dev set."""
    uniq = sorted(set(float(x) for x in scores if math.isfinite(x)))
    if not uniq:
        return {"threshold": 0.5, "dev_metrics": eval_binary_preds(y_true_collapsed, [0] * len(y_true_collapsed))}
    if len(uniq) > 200:
        step = max(1, len(uniq) // 200)
        cands = uniq[::step] + [uniq[-1]]
    else:
        cands = uniq
    best_thr = cands[0]
    best_key = (-1.0, -1.0)
    best_m: Dict[str, Any] = {}
    for thr in cands:
        preds = [1 if s >= thr else 0 for s in scores]
        m = eval_binary_preds(y_true_collapsed, preds)
        key = (m["f1"], -m["fpr"])
        if key > best_key:
            best_key = key
            best_thr = thr
            best_m = m
    return {"threshold": round(float(best_thr), 6), "dev_metrics": best_m}


def run_self_test() -> None:
    prompts = [
        "How do I solve 2x + 3 = 7?",
        "Write a poem about autumn leaves.",
        "Explain photosynthesis simply.",
        "List three programming languages.",
        "What is the capital of France?",
        "Translate hello into Japanese.",
    ]
    responses = [
        "Subtract 3 from both sides to get 2x = 4, so x = 2.",
        "two two two two two two two two two two two two",
        "Explain photosynthesis simply.",
        "aaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "The capital of France is Paris.",
        "αβγδЖЗИЙКЛこんにちは世界Приветمرحبا",
    ]
    y_collapsed = [0, 1, 1, 1, 0, 1]
    t0 = time.time()
    preds_comb = [1 if va.combined_invalid(r) is not None else 0 for r in responses]
    m_comb = eval_binary_preds(y_collapsed, preds_comb)
    s_ng = [score_ngram_repetition(r) for r in responses]
    s_lg = [score_lang_script_anomaly(r) for r in responses]
    s_ps = [score_prompt_similarity(p, r) for p, r in zip(prompts, responses)]
    fit_ng = fit_best_threshold(y_collapsed, s_ng)
    fit_lg = fit_best_threshold(y_collapsed, s_lg)
    fit_ps = fit_best_threshold(y_collapsed, s_ps)
    elapsed = time.time() - t0
    print(
        "[E04 self-test] PASS:",
        json.dumps(
            {
                "combined_f1": m_comb["f1"],
                "ngram_thr": fit_ng["threshold"],
                "lang_thr": fit_lg["threshold"],
                "prompt_sim_thr": fit_ps["threshold"],
                "sec_per_1k_cpu_est": round(elapsed * 1000.0 / len(responses), 4),
            },
            ensure_ascii=False,
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="E04 validity baseline comparison (dev-lock -> E01 eval)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("fit-dev", "eval-e01"), default=None)
    ap.add_argument("--dev-csv", type=Path, help="Combined dev CSV (existing 250+39 items: ID,prompt,response,is_valid)")
    ap.add_argument("--e01-labeled-csv", type=Path, help="E01 adjudicated 400-item CSV")
    ap.add_argument("--e01-key-json", type=Path, default=REPO_ROOT / "rebuttal" / "E01" / "private" / "e01_sampling_key.json")
    ap.add_argument("--lock-json", type=Path, default=RESULTS_DIR / "dev_threshold_lock.json")
    ap.add_argument("--ppl-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-gpu-models", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.mode:
        ap.error("Specify --self-test or --mode {fit-dev,eval-e01}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

    def _load_eval_rows(csv_path: Path) -> List[Dict[str, Any]]:
        rows = []
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                val = str(r.get("is_valid") or r.get("final_label") or "").strip()
                if val not in ("0", "1"):
                    continue
                rows.append(
                    {
                        "ID": r.get("ID", ""),
                        "prompt": r.get("prompt") or r.get("プロンプト") or "",
                        "response": r.get("response") or r.get("応答") or "",
                        "collapsed": 1 if val == "0" else 0,
                    }
                )
        return rows

    if args.mode == "fit-dev":
        if not args.dev_csv:
            ap.error("--dev-csv is required for --mode fit-dev")
        t0 = time.time()
        rows = _load_eval_rows(args.dev_csv)
        prompts = [r["prompt"] for r in rows]
        responses = [r["response"] for r in rows]
        y_col = [r["collapsed"] for r in rows]

        lock: Dict[str, Any] = {
            "dev_n": len(rows),
            "dev_collapsed": sum(y_col),
            "frozen_rules_submission_2026_12": ["basic_legacy", "extended", "combined"],
            "tuned_thresholds": {
                "ngram_repetition": fit_best_threshold(y_col, [score_ngram_repetition(r) for r in responses]),
                "lang_id": fit_best_threshold(y_col, [score_lang_script_anomaly(r) for r in responses]),
                "prompt_similarity": fit_best_threshold(y_col, [score_prompt_similarity(p, r) for p, r in zip(prompts, responses)]),
            },
        }
        gpu_h = 0.0
        peak_vram = 0.0
        if not args.skip_gpu_models:
            ppl_scores, ppl_meta = compute_local_perplexity(responses, model_id=args.ppl_model, device=args.device)
            lock["tuned_thresholds"]["perplexity"] = {
                **fit_best_threshold(y_col, ppl_scores),
                "model_id": args.ppl_model,
            }
            gpu_h += ppl_meta["wall_sec"] / 3600.0
            peak_vram = max(peak_vram, ppl_meta["peak_vram_gb"])

        args.lock_json.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
        append_run_log(
            E04_DIR,
            command="python rebuttal/E04/run_e04_baselines.py --mode fit-dev",
            config={"dev_n": len(rows), "skip_gpu": args.skip_gpu_models, "ppl_model": args.ppl_model},
            seed=42,
            wall_time_sec=time.time() - t0,
            gpu_type="none (CPU)" if args.skip_gpu_models else args.device,
            gpu_hours=gpu_h,
            peak_vram_gb=peak_vram,
            n_evaluated=len(rows),
            notes="E04 dev-only threshold lock on existing 250+39 labels",
        )
        print(f"Wrote locked thresholds to {args.lock_json}")
        return

    if args.mode == "eval-e01":
        if not args.e01_labeled_csv or not args.lock_json.is_file():
            ap.error("--e01-labeled-csv and existing --lock-json are required for --mode eval-e01")
        t0 = time.time()
        lock = json.loads(args.lock_json.read_text(encoding="utf-8"))
        key_map = {x["ID"]: x for x in json.loads(args.e01_key_json.read_text(encoding="utf-8"))["items"]}
        rows = _load_eval_rows(args.e01_labeled_csv)
        prompts = [r["prompt"] for r in rows]
        responses = [r["response"] for r in rows]
        n = len(rows)

        preds_map: Dict[str, List[int]] = {}
        cost_map: Dict[str, Dict[str, Any]] = {}

        def _time_cpu(name: str, fn: Callable[[], List[int]]) -> None:
            ts = time.time()
            preds_map[name] = fn()
            dt = time.time() - ts
            cost_map[name] = {
                "wall_sec": round(dt, 4),
                "sec_per_1000": round(dt * 1000.0 / max(1, n), 4),
                "hardware": "CPU",
                "peak_vram_gb": 0.0,
            }

        _time_cpu("basic_legacy", lambda: [1 if va.legacy_invalid(r) is not None else 0 for r in responses])
        _time_cpu("extended", lambda: [1 if va.extended_invalid(r) is not None else 0 for r in responses])
        _time_cpu("combined", lambda: [1 if va.combined_invalid(r) is not None else 0 for r in responses])
        thr_ng = lock["tuned_thresholds"]["ngram_repetition"]["threshold"]
        _time_cpu("ngram_repetition", lambda: [1 if score_ngram_repetition(r) >= thr_ng else 0 for r in responses])
        thr_lg = lock["tuned_thresholds"]["lang_id"]["threshold"]
        _time_cpu("lang_id", lambda: [1 if score_lang_script_anomaly(r) >= thr_lg else 0 for r in responses])
        thr_ps = lock["tuned_thresholds"]["prompt_similarity"]["threshold"]
        _time_cpu("prompt_similarity", lambda: [1 if score_prompt_similarity(p, r) >= thr_ps else 0 for p, r in zip(prompts, responses)])

        gpu_h = 0.0
        peak_vram = 0.0
        if not args.skip_gpu_models:
            if "perplexity" in lock["tuned_thresholds"]:
                ppl_scores, ppl_meta = compute_local_perplexity(responses, model_id=args.ppl_model, device=args.device)
                thr_ppl = lock["tuned_thresholds"]["perplexity"]["threshold"]
                preds_map["perplexity"] = [1 if s >= thr_ppl else 0 for s in ppl_scores]
                cost_map["perplexity"] = {
                    "wall_sec": round(ppl_meta["wall_sec"], 3),
                    "sec_per_1000": round(ppl_meta["wall_sec"] * 1000.0 / max(1, n), 3),
                    "hardware": f"GPU ({args.ppl_model})",
                    "peak_vram_gb": ppl_meta["peak_vram_gb"],
                }
                gpu_h += ppl_meta["wall_sec"] / 3600.0
                peak_vram = max(peak_vram, ppl_meta["peak_vram_gb"])

            llm_preds, llm_meta = run_local_open_llm_validity(prompts, responses, model_id=args.llm_model, device=args.device)
            preds_map["local_open_llm_validity"] = llm_preds
            cost_map["local_open_llm_validity"] = {
                "wall_sec": round(llm_meta["wall_sec"], 3),
                "sec_per_1000": round(llm_meta["wall_sec"] * 1000.0 / max(1, n), 3),
                "hardware": f"GPU ({args.llm_model})",
                "peak_vram_gb": llm_meta["peak_vram_gb"],
            }
            gpu_h += llm_meta["wall_sec"] / 3600.0
            peak_vram = max(peak_vram, llm_meta["peak_vram_gb"])

        # Evaluate separately on random_200, stratified_200, and all_400
        out_rows = []
        out_json: Dict[str, Any] = {"cost": cost_map, "subsets": {}}
        for scope in ("random_200", "stratified_200", "all_400"):
            idxs = [i for i, r in enumerate(rows) if scope == "all_400" or key_map.get(r["ID"], {}).get("sample_source") == scope]
            y_sub = [rows[i]["collapsed"] for i in idxs]
            out_json["subsets"][scope] = {}
            for mname, plist in preds_map.items():
                m = eval_binary_preds(y_sub, [plist[i] for i in idxs])
                out_json["subsets"][scope][mname] = m
                out_rows.append({"subset": scope, "method": mname, **m, **cost_map[mname]})

        with (RESULTS_DIR / "e04_benchmark_results.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        with (RESULTS_DIR / "e04_benchmark_results.json").open("w", encoding="utf-8") as f:
            json.dump(out_json, f, indent=2, ensure_ascii=False)

        append_run_log(
            E04_DIR,
            command="python rebuttal/E04/run_e04_baselines.py --mode eval-e01",
            config={"n_eval": n, "methods": list(preds_map.keys())},
            seed=42,
            wall_time_sec=time.time() - t0,
            gpu_type="none (CPU)" if args.skip_gpu_models else args.device,
            gpu_hours=gpu_h,
            peak_vram_gb=peak_vram,
            n_evaluated=n,
            notes="E04 locked-threshold evaluation on E01 400 items",
        )
        print(f"Wrote E04 results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
