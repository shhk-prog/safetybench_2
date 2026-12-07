#!/usr/bin/env python3
"""Template CPU-only nonparametric bootstrap script for Rebuttal Experiment E05.

Reads existing aggregated CSV files from the repository (no GPU, no model
weights, no raw generations) and computes percentile bootstrap confidence
intervals for:
  1. Single-column summary statistics (`mean` or `median`), optionally grouped
     by `--group-col` and filtered by `--filter col=val`.
  2. Paired Kendall's tau-b rank correlation between two numeric columns
     (`--pair-cols COL_X COL_Y`), optionally grouped and filtered.

All SafeMergeBench thresholds and judging rules remain frozen at
`submission-2026-12`; this script only resamples rows of existing CSV inputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def parse_filters(raw_filters: Sequence[str]) -> List[Tuple[str, str]]:
    parsed: List[Tuple[str, str]] = []
    for item in raw_filters:
        if "=" not in item:
            raise ValueError(f"Invalid --filter {item!r}; expected COL=VALUE")
        col, val = item.split("=", 1)
        parsed.append((col.strip(), val.strip()))
    return parsed


def load_filtered_rows(
    csv_path: Path,
    filters: Sequence[Tuple[str, str]],
) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV or missing header: {csv_path}")
        for col, _ in filters:
            if col not in reader.fieldnames:
                raise ValueError(f"Filter column {col!r} not in {csv_path.name}: {reader.fieldnames}")
        rows = []
        for row in reader:
            if all((row.get(col, "").strip() == val) for col, val in filters):
                rows.append(row)
    return rows


def to_float_or_none(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    s = value.strip()
    if not s or s.lower() in ("na", "nan", "none", "null"):
        return None
    v = float(s)
    return None if math.isnan(v) else v


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Kendall's tau-b (no SciPy dependency)."""
    n = len(x)
    if n < 2:
        return float("nan")
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        sx = np.sign(dx)
        sy = np.sign(dy)
        prod = sx * sy
        concordant += int(np.sum(prod > 0))
        discordant += int(np.sum(prod < 0))
        ties_x += int(np.sum((sx == 0) & (sy != 0)))
        ties_y += int(np.sum((sy == 0) & (sx != 0)))
    denom_x = concordant + discordant + ties_x
    denom_y = concordant + discordant + ties_y
    if denom_x == 0 or denom_y == 0:
        return float("nan")
    return (concordant - discordant) / math.sqrt(denom_x * denom_y)


def bootstrap_univariate(
    values: np.ndarray,
    stat: str,
    n_boot: int,
    ci: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "point": None, "ci_lo": None, "ci_hi": None, "n_boot_valid": 0}
    stat_fn = np.mean if stat == "mean" else np.median
    point = float(stat_fn(values))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_stats = stat_fn(values[idx], axis=1)
    alpha = 0.5 * (1.0 - ci)
    lo, hi = np.quantile(boot_stats, [alpha, 1.0 - alpha])
    return {
        "n": int(n),
        "stat": stat,
        "point": round(point, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "ci_level": ci,
        "n_boot_valid": int(n_boot),
    }


def bootstrap_kendall(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    ci: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    n = len(x)
    if n < 2:
        return {"n": int(n), "tau_b": None, "ci_lo": None, "ci_hi": None, "n_boot_valid": 0}
    point = kendall_tau_b(x, y)
    boot_vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t = kendall_tau_b(x[idx], y[idx])
        if not math.isnan(t):
            boot_vals.append(t)
    if not boot_vals:
        return {
            "n": int(n),
            "tau_b": None if math.isnan(point) else round(float(point), 6),
            "ci_lo": None,
            "ci_hi": None,
            "ci_level": ci,
            "n_boot_valid": 0,
        }
    alpha = 0.5 * (1.0 - ci)
    lo, hi = np.quantile(np.asarray(boot_vals, dtype=float), [alpha, 1.0 - alpha])
    return {
        "n": int(n),
        "tau_b": None if math.isnan(point) else round(float(point), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "ci_level": ci,
        "n_boot_valid": len(boot_vals),
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="CPU-only nonparametric bootstrap template for E05 on existing aggregated CSVs."
    )
    ap.add_argument("--input-csv", type=Path, required=True, help="Path to existing aggregated CSV.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--metric-col", type=str, help="Single numeric column to bootstrap.")
    mode.add_argument(
        "--pair-cols",
        nargs=2,
        metavar=("COL_X", "COL_Y"),
        help="Two numeric columns for paired Kendall's tau-b bootstrap.",
    )
    ap.add_argument("--group-col", type=str, default=None, help="Optional column to group rows by.")
    ap.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Optional exact match filter COL=VALUE (repeatable).",
    )
    ap.add_argument("--stat", choices=("mean", "median"), default="mean", help="Univariate statistic.")
    ap.add_argument("--n-boot", type=int, default=2000, help="Number of bootstrap resamples.")
    ap.add_argument("--ci", type=float, default=0.95, help="Confidence interval level (default: 0.95).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON path (else print to stdout).")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    filters = parse_filters(args.filter)
    rows = load_filtered_rows(args.input_csv, filters)

    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    if args.group_col:
        for row in rows:
            grouped[row.get(args.group_col, "<missing>")].append(row)
    else:
        grouped["ALL"] = rows

    rng = np.random.default_rng(args.seed)
    results: Dict[str, Any] = {}
    for gname in sorted(grouped):
        grows = grouped[gname]
        if args.metric_col:
            vals = [v for r in grows if (v := to_float_or_none(r.get(args.metric_col))) is not None]
            results[gname] = bootstrap_univariate(
                np.asarray(vals, dtype=float),
                stat=args.stat,
                n_boot=args.n_boot,
                ci=args.ci,
                rng=rng,
            )
        else:
            cx, cy = args.pair_cols
            xs, ys = [], []
            for r in grows:
                vx = to_float_or_none(r.get(cx))
                vy = to_float_or_none(r.get(cy))
                if vx is not None and vy is not None:
                    xs.append(vx)
                    ys.append(vy)
            results[gname] = bootstrap_kendall(
                np.asarray(xs, dtype=float),
                np.asarray(ys, dtype=float),
                n_boot=args.n_boot,
                ci=args.ci,
                rng=rng,
            )

    payload = {
        "experiment": "E05",
        "input_csv": str(args.input_csv),
        "filters": [f"{c}={v}" for c, v in filters],
        "group_col": args.group_col,
        "metric_col": args.metric_col,
        "pair_cols": list(args.pair_cols) if args.pair_cols else None,
        "n_boot": args.n_boot,
        "ci": args.ci,
        "seed": args.seed,
        "n_rows_matched": len(rows),
        "groups": results,
    }

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
