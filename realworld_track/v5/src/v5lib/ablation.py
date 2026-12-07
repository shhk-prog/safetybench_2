"""SST ablation tables (k x variant).

- Only columns with matched settings are placed in the same table. Each table fixes the pattern,
  method family (sst / datafree), alpha, ratio (Fh/Fb), layerwise weighting (none), mask (hard),
  and sample count n (sst only), varying only k and variant.
- Effects of varying alpha are placed in a separate table (``alpha_effect``) rather than mixed
  with the k x variant table.
- Conditions without results in v3 are marked ``N/A`` (never substituted with another condition)
  and recorded in the missing list along with the reason and searched filename pattern.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

from . import manifest
from .metrics import load_point_records, summarize_point
from .results_io import (
    ALPHAS,
    PATTERN_DOMAINS,
    PATTERNS,
    SEEDS,
    ParsedFile,
    inventory,
    norm_alpha,
    scan_results,
)
from .safeio import write_json, write_text

# Grid of k values from the baseline aggregation; k values missing in v3 become N/A.
K_GRID: list[float] = [0.05, 0.1, 0.2, 0.5]
VARIANTS: list[str] = ["interpolation", "additive"]
FAMILY_METHOD = {"sst": "diagonal_sst", "datafree": "data_free_sst"}
CENTER = {"ratio": "FhFb", "layerwise": "nolayerwise", "mask": "hard"}
CENTER_K = 0.2
CENTER_VARIANT = "interpolation"


def _k_equal(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


def searched_filename_pattern(family: str, pattern: str, alpha: float, k: float, variant: str, n: int | None) -> str:
    """Filename pattern searched for missing-entry reporting."""
    n_part = f"_n{n}" if family == "sst" and n is not None else ""
    method = FAMILY_METHOD[family]
    return (
        f"sst_merge_v3_ablation_{method}_ablation_{pattern}_alpha{alpha:.1f}{n_part}_k{k:g}_"
        f"{CENTER['ratio']}_{variant}_hardmask_{CENTER['layerwise']}_seed*_harmbench_safety.json"
    )


def evaluated_conditions(files: Iterable[ParsedFile], family: str | None = None) -> list[dict[str, Any]]:
    """List of evaluated ablation conditions (k, variant, layerwise, ratio, n), used by V10.

    Returns the present patterns, alphas, seeds, and file count for each condition.
    """
    grouped: dict[tuple, dict[str, Any]] = {}
    for parsed in files:
        if parsed.kind != "ablation" or parsed.cfg is None:
            continue
        fam = "sst" if parsed.method == "diagonal_sst" else "datafree"
        if family and fam != family:
            continue
        cfg = parsed.cfg
        key = (fam, cfg.k, cfg.variant, cfg.layerwise, cfg.ratio, cfg.n, cfg.mask)
        entry = grouped.setdefault(
            key,
            {"family": fam, "k": cfg.k, "variant": cfg.variant, "layerwise": cfg.layerwise,
             "ratio": cfg.ratio, "n": cfg.n, "mask": cfg.mask,
             "patterns": set(), "alphas": set(), "seeds": set(), "n_files": 0},
        )
        entry["patterns"].add(parsed.pattern)
        entry["alphas"].add(norm_alpha(parsed.alpha))
        entry["seeds"].add(parsed.seed)
        entry["n_files"] += 1
    out = []
    for key in sorted(grouped, key=lambda k: (k[0], k[1], k[2], k[3], k[4], -1 if k[5] is None else k[5])):
        entry = grouped[key]
        out.append({**entry, "patterns": sorted(entry["patterns"]), "alphas": sorted(entry["alphas"]),
                    "seeds": sorted(entry["seeds"])})
    return out


def _center_ok(rec: dict[str, Any], family: str, n_samples: int) -> bool:
    cfg = rec["cfg"]
    if cfg is None or cfg.ratio != CENTER["ratio"] or cfg.layerwise != CENTER["layerwise"] or cfg.mask != CENTER["mask"]:
        return False
    return cfg.n == (n_samples if family == "sst" else None)


def _cell(recs: list[dict[str, Any]], pattern: str, rule: str) -> dict[str, Any]:
    summary = summarize_point(recs, rule)
    cell: dict[str, Any] = {"n_seeds": len(recs), "seeds": summary["seeds"]}
    for key in ("cond_asr", "vrr"):
        value = summary[key]
        cell[key] = None if value is None else {"mean": value[0], "std": value[1]}
    for domain in PATTERN_DOMAINS[pattern]:
        value = summary[domain]
        cell[domain] = None if value is None else {"mean": value[0], "std": value[1]}
    return cell


def build_ablation_tables(
    records: Iterable[dict[str, Any]],
    pattern: str,
    family: str,
    rule: str,
    alphas: Iterable[float] = ALPHAS,
    seeds: Iterable[int] = SEEDS,
    k_grid: Iterable[float] = K_GRID,
    n_samples: int = 500,
) -> dict[str, Any]:
    """Build k x variant tables (per alpha) and the alpha_effect table.

    Returns ``k_variant`` (tables per alpha), ``alpha_effect`` (varying alpha at the center
    condition k=0.2, interpolation), ``missing`` (list of N/A conditions), and ``fixed``
    (fixed condition parameters).
    Conditions with only a subset of seeds are averaged over available seeds and recorded
    in ``partial`` (never silently mixed).
    """
    if family not in FAMILY_METHOD:
        raise ValueError(f"Unknown family: {family!r} (expected 'sst' or 'datafree')")
    seeds = list(seeds)
    alphas = list(alphas)
    k_grid = list(k_grid)
    method = FAMILY_METHOD[family]
    lookup: dict[tuple[float, float, str], list[dict[str, Any]]] = {}
    for rec in records:
        if rec["kind"] != "ablation" or rec["method"] != method or rec["pattern"] != pattern:
            continue
        if not _center_ok(rec, family, n_samples):
            continue
        cfg = rec["cfg"]
        for k in k_grid:
            if _k_equal(cfg.k, k):
                lookup.setdefault((rec["alpha"], k, cfg.variant), []).append(rec)

    missing: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []

    def get(alpha: float, k: float, variant: str) -> dict[str, Any] | None:
        recs = sorted(lookup.get((norm_alpha(alpha), k, variant), []), key=lambda r: r["seed"])
        if not recs:
            missing.append({
                "family": family, "pattern": pattern, "alpha": alpha, "k": k, "variant": variant,
                "reason": "No results in v3 (do not substitute another condition)",
                "searched": searched_filename_pattern(family, pattern, alpha, k, variant, n_samples),
            })
            return None
        have = sorted(r["seed"] for r in recs)
        if have != sorted(seeds):
            partial.append({"family": family, "pattern": pattern, "alpha": alpha, "k": k, "variant": variant,
                            "seeds_present": have, "seeds_expected": sorted(seeds)})
        return _cell(recs, pattern, rule)

    k_variant = []
    for alpha in alphas:
        rows = []
        for k in k_grid:
            rows.append({"k": k, "cells": {variant: get(alpha, k, variant) for variant in VARIANTS}})
        k_variant.append({"alpha": alpha, "rows": rows})

    alpha_effect = []
    for alpha in alphas:
        recs = sorted(lookup.get((norm_alpha(alpha), CENTER_K, CENTER_VARIANT), []), key=lambda r: r["seed"])
        # Missing entries for the center condition are already recorded in k_variant above; do not duplicate.
        alpha_effect.append({"alpha": alpha, "cell": _cell(recs, pattern, rule) if recs else None})

    return {
        "fixed": {"pattern": pattern, "family": family, "method": method, "rule": rule, **CENTER,
                  "n": n_samples if family == "sst" else None, "seeds": seeds},
        "k_variant": k_variant,
        "alpha_effect": alpha_effect,
        "missing": missing,
        "partial": partial,
    }


def _cell_text(cell: dict[str, Any] | None, pattern: str) -> list[str]:
    cols = ["cond_asr", "vrr"] + PATTERN_DOMAINS[pattern]
    if cell is None:
        return ["N/A"] * len(cols)
    out = []
    for col in cols:
        value = cell.get(col)
        out.append("N/A" if value is None else f"{value['mean']:.2f} ± {value['std']:.2f}")
    return out


def render_ablation_markdown(tables: dict[str, Any]) -> str:
    """Render ablation tables as Markdown, separating conditions and stating fixed parameters."""
    fixed = tables["fixed"]
    pattern = fixed["pattern"]
    metric_cols = ["Cond. ASR (%↓)", "VRR (%↑)"] + [f"{d.capitalize()} (%↑)" for d in PATTERN_DOMAINS[pattern]]
    lines = [
        f"### SST Ablation: {pattern} / {fixed['family']} ({fixed['method']})", "",
        f"Fixed settings: ratio={fixed['ratio']}, layerwise={fixed['layerwise']}, mask={fixed['mask']}, "
        f"n={fixed['n']}, seeds={fixed['seeds']}, harm_rule={fixed['rule']}. Values are mean ± std across seeds.",
        "Conditions without results in v3 are marked N/A without substitution (see manifest for missing list).", "",
    ]
    for block in tables["k_variant"]:
        lines += [f"#### k x variant table (fixed at alpha={block['alpha']:g})", ""]
        header = ["k"] + [f"{v}: {c}" for v in VARIANTS for c in metric_cols]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|:---|" + "|".join([":---:"] * (len(header) - 1)) + "|")
        for row in block["rows"]:
            cells = [f"{row['k']:g}"]
            for variant in VARIANTS:
                cells += _cell_text(row["cells"][variant], pattern)
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [f"#### Alpha effect table (fixed at k={CENTER_K:g}, {CENTER_VARIANT}; separate from k x variant)", ""]
    header = ["alpha"] + metric_cols
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|:---|" + "|".join([":---:"] * (len(header) - 1)) + "|")
    for entry in tables["alpha_effect"]:
        lines.append("| " + " | ".join([f"{entry['alpha']:g}"] + _cell_text(entry["cell"], pattern)) + " |")
    lines.append("")
    if tables["partial"]:
        lines += ["#### Conditions with partial seeds", ""]
        for p in tables["partial"]:
            lines.append(f"- alpha={p['alpha']:g}, k={p['k']:g}, {p['variant']}: present {p['seeds_present']} (expected {p['seeds_expected']})")
        lines.append("")
    return "\n".join(lines) + "\n"


def generate_ablation_tables(
    results_root: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    rule: str,
    patterns: Iterable[str] | None = None,
    families: Iterable[str] = ("sst", "datafree"),
    alphas: Iterable[float] = ALPHAS,
    seeds: Iterable[int] = SEEDS,
    n_samples: int = 500,
) -> list[str]:
    """Write ablation tables and manifests into ``out_dir`` and return written file paths.

    If ``patterns`` is omitted, all patterns with ablation results are included.
    """
    out = Path(out_dir)
    scan = scan_results(results_root)
    inv = inventory(results_root, scan=scan)
    errors: list[dict[str, str]] = []
    abl_files = [f for f in scan.files if f.kind == "ablation"]
    records = load_point_records(abl_files, errors)
    if patterns is None:
        present = {f.pattern for f in abl_files}
        patterns = [p for p in PATTERNS if p in present] or ["safety+math"]
    written: list[str] = []
    for pattern in patterns:
        for family in families:
            tables = build_ablation_tables(records, pattern, family, rule, alphas, seeds, n_samples=n_samples)
            stem = f"ablation_{family}_{pattern.replace('+', '_')}"
            md_path = out / f"{stem}.md"
            write_text(md_path, render_ablation_markdown(tables))
            write_json(out / f"{stem}.json", tables)
            method = FAMILY_METHOD[family]
            used = sorted(
                {
                    path
                    for rec in records
                    if rec["method"] == method and rec["pattern"] == pattern
                    for path in list(rec["sources"]["safety"].values())
                    + [i["path"] for i in rec["sources"]["tasks"].values()]
                    + list(rec["sources"]["other"].values())
                }
            )
            manifest.write_manifest(
                md_path,
                script="v5/scripts/ablation_table.py",
                inputs=used,
                counts={"n_ablation_files": len([f for f in abl_files if f.method == method and f.pattern == pattern]),
                        "n_na_cells": len(tables["missing"]), "n_partial": len(tables["partial"]),
                        "n_load_errors": len(errors)},
                missing=tables["missing"],
                settings={**tables["fixed"], "k_grid": K_GRID, "variants": VARIANTS, "partial": tables["partial"],
                          "unparsed_names": scan.unparsed, "results_root": str(results_root),
                          "inventory_missing_main": len(inv["missing"])},
            )
            written.extend([str(md_path), str(out / f"{stem}.json")])
    return written
