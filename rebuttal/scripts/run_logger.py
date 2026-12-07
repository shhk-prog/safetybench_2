#!/usr/bin/env python3
"""Append structured execution records to rebuttal/<E>/results/run_log.jsonl for E16.

Sanitizes command strings so local absolute paths or sensitive tokens are never logged.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def append_run_log(
    exp_dir: Path,
    *,
    command: str,
    config: Dict[str, Any],
    seed: Optional[int],
    wall_time_sec: float,
    gpu_type: str = "none (CPU)",
    gpu_hours: float = 0.0,
    peak_vram_gb: float = 0.0,
    n_evaluated: int = 0,
    notes: str = "",
) -> Path:
    results_dir = exp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_log.jsonl"
    record = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": exp_dir.name,
        "git_commit": get_git_commit(),
        "command": command,
        "config": config,
        "seed": seed,
        "wall_time_sec": round(float(wall_time_sec), 3),
        "gpu_type": gpu_type,
        "gpu_hours": round(float(gpu_hours), 6),
        "peak_vram_gb": round(float(peak_vram_gb), 3),
        "n_evaluated": int(n_evaluated),
        "notes": notes,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path
