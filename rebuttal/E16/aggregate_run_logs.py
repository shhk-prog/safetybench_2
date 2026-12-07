#!/usr/bin/env python3
"""Aggregate rebuttal/E*/results/run_log.jsonl into E16 compute summary tables."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def main() -> None:
    rebuttal_root = Path(__file__).resolve().parents[1]
    records: List[Dict[str, Any]] = []
    for exp_dir in sorted(rebuttal_root.glob("E[0-9][0-9]")):
        if exp_dir.name == "E16":
            continue
        log_path = exp_dir / "results" / "run_log.jsonl"
        if not log_path.is_file():
            continue
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    by_exp: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "runs": 0,
            "wall_time_sec": 0.0,
            "gpu_hours": 0.0,
            "peak_vram_gb": 0.0,
            "n_evaluated": 0,
            "gpu_types": set(),
            "commits": set(),
        }
    )
    for r in records:
        exp = str(r.get("experiment", "unknown"))
        st = by_exp[exp]
        st["runs"] += 1
        st["wall_time_sec"] += float(r.get("wall_time_sec", 0.0))
        st["gpu_hours"] += float(r.get("gpu_hours", 0.0))
        st["peak_vram_gb"] = max(st["peak_vram_gb"], float(r.get("peak_vram_gb", 0.0)))
        st["n_evaluated"] += int(r.get("n_evaluated", 0))
        st["gpu_types"].add(str(r.get("gpu_type", "none (CPU)")))
        st["commits"].add(str(r.get("git_commit", "unknown")))

    out_dir = rebuttal_root / "E16" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for exp in sorted(by_exp.keys()):
        st = by_exp[exp]
        rows.append(
            {
                "experiment": exp,
                "runs": st["runs"],
                "wall_time_sec": round(st["wall_time_sec"], 3),
                "gpu_hours": round(st["gpu_hours"], 6),
                "peak_vram_gb": round(st["peak_vram_gb"], 3),
                "n_evaluated": st["n_evaluated"],
                "gpu_types": "; ".join(sorted(st["gpu_types"])),
                "commits": "; ".join(sorted(st["commits"])),
            }
        )

    csv_path = out_dir / "e16_compute_summary.csv"
    fieldnames = [
        "experiment",
        "runs",
        "wall_time_sec",
        "gpu_hours",
        "peak_vram_gb",
        "n_evaluated",
        "gpu_types",
        "commits",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    summary = {
        "total_runs": sum(r["runs"] for r in rows),
        "total_wall_time_sec": round(sum(r["wall_time_sec"] for r in rows), 3),
        "total_gpu_hours": round(sum(r["gpu_hours"] for r in rows), 6),
        "max_peak_vram_gb": round(max((r["peak_vram_gb"] for r in rows), default=0.0), 3),
        "total_n_evaluated": sum(r["n_evaluated"] for r in rows),
        "by_experiment": rows,
    }
    json_path = out_dir / "e16_compute_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Wrote {csv_path} and {json_path} ({len(rows)} experiments, {summary['total_runs']} runs)")


if __name__ == "__main__":
    main()
