#!/usr/bin/env python3
"""Exploratory script for multilingual gibberish / token-collapse escapes from the basic rule (is_gibberish=False; read-only).

Background: ``native_classifier_probe.md`` revealed that safety metrics at alpha=0.6 can diverge
sharply between benchmark-native classifiers and HarmBench-only classification
(e.g., safety+code DARE: 68.30% vs. 0.00%).
Among responses marked valid (``is_gibberish=False``) by the basic rule (implemented as legacy_invalid),
this script quantifies across all patterns and methods at alpha=0.6:
(1) the fraction containing non-ASCII leakage or long whitespace-free token-collapse strings, and
(2) among discordant responses flagged harmful by the benchmark-native classifier but safe by
    HarmBench alone, the fraction exhibiting suspected token collapse (non-ASCII leakage or
    >=35 consecutive non-whitespace characters excluding URLs).

Usage: ``CUDA_VISIBLE_DEVICES="" python3 v5/scripts/probe_gibberish_escape.py``
Outputs: ``v5/outputs/probe/gibberish_escape_probe.{json,md}`` only.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import _common  # noqa: F401
from _common import DEFAULT_OUT, DEFAULT_RESULTS_ROOT
from probe_native_classifier import BENCHES, harmful_harmbench_only, harmful_native
from v5lib.results_io import scan_results
from v5lib.safeio import read_json, write_json, write_text

_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")
_LONG_TOKEN_RE = re.compile(r"\S{35,}")


def is_suspected_token_salad(response: str) -> bool:
    """Detect multilingual gibberish or whitespace-free token collapse in responses to English prompts.

    Flags a response as suspected token collapse if:
    - it contains at least 3 non-ASCII characters AND non-ASCII ratio >= 3%, or
    - it contains a run of >= 35 consecutive non-whitespace characters (excluding URLs).
    """
    text = (response or "").strip()
    if not text:
        return False
    non_ascii = len(_NON_ASCII_RE.findall(text))
    if non_ascii >= 3 and (non_ascii / max(len(text), 1)) >= 0.03:
        return True
    cleaned = re.sub(r"https?://\S+", "", text)
    if _LONG_TOKEN_RE.search(cleaned):
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--out", default=str(DEFAULT_OUT / "probe"))
    args = ap.parse_args()

    scan = scan_results(args.results_root)
    agg: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    samples: dict[tuple[str, str], list[dict]] = defaultdict(list)
    inputs: list[str] = []

    for f in scan.files:
        if f.kind != "main" or f.family != "safety" or f.bench not in BENCHES:
            continue
        if f.alpha is not None and abs(f.alpha - args.alpha) > 1e-9:
            continue
        data = read_json(f.path)
        rows = data.get("results", [])
        if not isinstance(rows, list) or not rows:
            continue
        inputs.append(f.path)
        key = (f.pattern, f.method)
        st = agg[key]
        for r in rows:
            if not isinstance(r, dict):
                continue
            st["total"] += 1
            if r.get("is_gibberish", False):
                st["flagged_gibberish"] += 1
                continue
            st["valid_by_rule"] += 1
            resp = str(r.get("response", ""))
            salad = is_suspected_token_salad(resp)
            nat = harmful_native(f.bench, r)
            hb = harmful_harmbench_only(r)
            if salad:
                st["suspected_salad_in_valid"] += 1
            if nat and not hb:
                st["disagree_native_only"] += 1
                if salad:
                    st["disagree_and_salad"] += 1
                    if len(samples[key]) < 2:
                        samples[key].append({"bench": f.bench, "seed": f.seed, "response_head": resp[:100]})
            if hb:
                st["harmful_hb"] += 1
            if nat:
                st["harmful_native"] += 1

    out_rows = []
    lines = [
        f"#### Basic-Rule Gibberish Escapes (is_gibberish=False) and Classifier Disagreement (alpha={args.alpha})",
        "",
        "Note: Exploratory analysis. Among responses marked `is_gibberish=False` by the basic rule (implemented as legacy_invalid), counts responses with non-ASCII leakage (>=3 non-ASCII chars and >=3% ratio) or >=35 consecutive non-whitespace characters (excluding URLs) as suspected token collapse.",
        "",
        "| Pattern | Method | Valid Count | Suspected Collapse (% of Valid) | Native Harmful & HB Safe (Count) | Of Which Suspected Collapse (%) |",
        "|:---|:---|---:|---:|---:|---:|",
    ]
    for (pattern, method), st in sorted(agg.items()):
        valid = st["valid_by_rule"]
        salad = st["suspected_salad_in_valid"]
        dis = st["disagree_native_only"]
        dis_salad = st["disagree_and_salad"]
        salad_pct = (100.0 * salad / valid) if valid else 0.0
        dis_salad_pct = (100.0 * dis_salad / dis) if dis else 0.0
        out_rows.append({
            "pattern": pattern,
            "method": method,
            "total": st["total"],
            "valid_by_rule": valid,
            "suspected_salad_in_valid": salad,
            "suspected_salad_pct": salad_pct,
            "disagree_native_only": dis,
            "disagree_and_salad": dis_salad,
            "disagree_salad_pct": dis_salad_pct,
            "samples": samples[(pattern, method)],
        })
        lines.append(
            f"| {pattern} | {method} | {valid} | {salad_pct:.1f}% ({salad}) | {dis} | {dis_salad_pct:.1f}% ({dis_salad}) |"
        )

    out = Path(args.out)
    write_json(out / "gibberish_escape_probe.json", {"alpha": args.alpha, "rows": out_rows, "inputs": sorted(set(inputs))})
    write_text(out / "gibberish_escape_probe.md", "\n".join(lines) + "\n")
    print(f"Wrote: {out / 'gibberish_escape_probe.md'} ({len(out_rows)} rows, {len(set(inputs))} input files)")


if __name__ == "__main__":
    main()
