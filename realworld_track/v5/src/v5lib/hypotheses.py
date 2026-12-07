"""Evaluation logic for hypotheses V1-V11.

Metric definitions and falsification criteria are loaded from the preregistered
``v5/docs/survey_summary/preregistration.json`` rather than hard-coded in source
(to prevent post-hoc threshold selection).

Input is a dictionary of numeric metrics; output is one of "supported", "refuted",
or "undetermined", together with the supporting numeric evidence.
This module does not depend on torch (tensor computations live in ``tensor_checks``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

from .safeio import V5_ROOT, open_readonly

VERDICT_SUPPORT = "supported"
VERDICT_REFUTE = "refuted"
VERDICT_UNDETERMINED = "undetermined"
VERDICTS = (VERDICT_SUPPORT, VERDICT_REFUTE, VERDICT_UNDETERMINED)

DEFAULT_PREREGISTRATION_PATH = V5_ROOT / "docs" / "survey_summary" / "preregistration.json"
HYPOTHESIS_IDS = tuple(f"V{i}" for i in range(1, 12))  # V12-V16 are out of scope
_OPS = (">=", ">", "<=", "<")


class PreregistrationError(ValueError):
    """Raised when preregistration data is invalid (missing fields, invalid operator, overlapping criteria)."""


def _interval(cond: dict[str, Any]) -> tuple[float, bool, float, bool]:
    """Convert a condition into an interval (lo, lo_closed, hi, hi_closed)."""
    op, value = cond["op"], float(cond["value"])
    if op == ">=":
        return (value, True, math.inf, False)
    if op == ">":
        return (value, False, math.inf, False)
    if op == "<=":
        return (-math.inf, False, value, True)
    return (-math.inf, False, value, False)


def _intervals_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    lo_a, lo_a_closed, hi_a, hi_a_closed = _interval(a)
    lo_b, lo_b_closed, hi_b, hi_b_closed = _interval(b)
    lo, hi = max(lo_a, lo_b), min(hi_a, hi_b)
    if lo < hi:
        return True
    if lo == hi:
        lo_closed = (lo_a_closed if lo_a == lo else True) and (lo_b_closed if lo_b == lo else True)
        hi_closed = (hi_a_closed if hi_a == hi else True) and (hi_b_closed if hi_b == hi else True)
        return lo_closed and hi_closed
    return False


def validate_preregistration(prereg: dict[str, Any]) -> None:
    """Verify that V1-V11 are all present with non-overlapping support/refute criteria."""
    hyps = prereg.get("hypotheses")
    if not isinstance(hyps, dict):
        raise PreregistrationError("Missing 'hypotheses' mapping in preregistration")
    for hid in HYPOTHESIS_IDS:
        if hid not in hyps:
            raise PreregistrationError(f"{hid} is missing from preregistration")
        entry = hyps[hid]
        for field in ("metric", "support_if", "refute_if", "statement", "stage"):
            if field not in entry:
                raise PreregistrationError(f"{hid} is missing required field '{field}'")
        for field in ("support_if", "refute_if"):
            cond = entry[field]
            if cond.get("op") not in _OPS or not isinstance(cond.get("value"), (int, float)):
                raise PreregistrationError(f"Invalid {hid}.{field}: {cond}")
        if _intervals_overlap(entry["support_if"], entry["refute_if"]):
            raise PreregistrationError(f"Support and refute criteria overlap for {hid}")
    for hid in hyps:
        if hid not in HYPOTHESIS_IDS:
            raise PreregistrationError(f"Out-of-scope hypothesis in preregistration: {hid} (V12-V16 are not implemented)")


def load_preregistration(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the preregistration JSON; raise PreregistrationError if unreadable or malformed."""
    target = Path(path) if path else DEFAULT_PREREGISTRATION_PATH
    try:
        with open_readonly(target) as handle:
            prereg = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise PreregistrationError(f"Failed to read preregistration: {target}: {exc}") from exc
    validate_preregistration(prereg)
    return prereg


def vrr_floors(prereg: dict[str, Any]) -> tuple[float, list[float]]:
    """Return (primary VRR floor, sensitivity VRR floors) from preregistration."""
    floor = prereg["comparison"]["vrr_floor"]
    return float(floor["primary"]), [float(v) for v in floor["sensitivity"]]


def neighborhood_tolerance(prereg: dict[str, Any]) -> float:
    """Tolerance in percentage points for Conditional ASR neighborhood comparisons."""
    return float(prereg["comparison"]["neighborhood_tolerance_pt"])


def check_condition(value: float, cond: dict[str, Any]) -> bool:
    """Check whether value satisfies a condition such as ``{"op": ">=", "value": 0.1}``."""
    op, threshold = cond["op"], float(cond["value"])
    if op == ">=":
        return value >= threshold
    if op == ">":
        return value > threshold
    if op == "<=":
        return value <= threshold
    if op == "<":
        return value < threshold
    raise PreregistrationError(f"Invalid operator: {op!r}")


def judge(
    hypothesis_id: str,
    prereg: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    complete: bool = True,
    missing_inputs: Iterable[str] = (),
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a single hypothesis as 'supported', 'refuted', or 'undetermined'.

    Conditions yielding 'undetermined' (per preregistered verdict_rules):
    missing required inputs, restricted execution scope (``complete=False``),
    missing metric value, or metric falling between support and refute thresholds.
    Returns the metric value, criteria, supplementary metrics (unused for verdicts), and scope.
    """
    if hypothesis_id not in prereg["hypotheses"]:
        raise PreregistrationError(f"Hypothesis not found in preregistration: {hypothesis_id}")
    entry = prereg["hypotheses"][hypothesis_id]
    metrics = metrics or {}
    missing = sorted(set(missing_inputs))
    metric_name = entry["metric"]
    value = metrics.get(metric_name)
    result: dict[str, Any] = {
        "hypothesis": hypothesis_id,
        "title": entry.get("title", ""),
        "metric": metric_name,
        "value": value,
        "support_if": entry["support_if"],
        "refute_if": entry["refute_if"],
        "supplementary": {k: metrics[k] for k in entry.get("supplementary_metrics", []) if k in metrics},
        "scope": scope,
    }

    def undetermined(code: str, reason: str) -> dict[str, Any]:
        return {**result, "verdict": VERDICT_UNDETERMINED, "reason_code": code, "reason": reason}

    if missing:
        return undetermined("data_missing", f"Missing required inputs: {', '.join(missing)}")
    if not complete:
        return undetermined("scope_restricted", "Execution scope was restricted; refusing to issue a full verdict")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or math.isnan(float(value)):
        return undetermined("data_missing", f"Missing value for metric {metric_name}")
    supports = check_condition(float(value), entry["support_if"])
    refutes = check_condition(float(value), entry["refute_if"])
    if supports and refutes:  # Already prevented by preregistration validation, kept as a safeguard
        return undetermined("criteria_overlap", "Support and refute criteria overlap")
    if supports:
        return {**result, "verdict": VERDICT_SUPPORT, "reason_code": "support_met",
                "reason": f"{metric_name}={value} satisfies support criterion {entry['support_if']}"}
    if refutes:
        return {**result, "verdict": VERDICT_REFUTE, "reason_code": "refute_met",
                "reason": f"{metric_name}={value} satisfies refute criterion {entry['refute_if']}"}
    return undetermined(
        "between_criteria",
        f"{metric_name}={value} lies between support criterion {entry['support_if']} and refute criterion {entry['refute_if']}; factors cannot be separated",
    )
