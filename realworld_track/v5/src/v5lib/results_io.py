"""Result file loading layer for v3/results/vllm/debug_limit320 (read-only).

- Parses result filenames (method, pattern, alpha, seed, metric type, ablation config).
- Resolves coexistence of per-task ("new") and per-domain ("old") utility files
  (preferring the per-task format and recording the choice).
- ``inventory``: file counts, missing entries relative to expected conditions, setting summaries,
  and input paths.

All inputs are opened read-only. Corrupt JSON or unparseable filenames are recorded rather than
raising (recoverable errors). Fatal errors such as a missing results root raise immediately.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .safeio import open_readonly

# ---------------------------------------------------------------------------
# Constants (result file naming contract)
# ---------------------------------------------------------------------------

PATTERNS: list[str] = [
    "safety+math",
    "safety+code",
    "safety+medical",
    "safety+math+code+medical",
]
SEEDS: list[int] = [42, 43, 44]
ALPHAS: list[float] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

ALPHA_METHODS: list[str] = [
    "diagonal_sst_main",
    "data_free_sst_main",
    "task_arithmetic",
    "ties",
    "dare",
    "della",
]
# Note: 'mergealign' refers to LM-Cocktail (Hammoud et al.; repository hammoudhasan/MergeAlign).
SINGLE_METHODS: list[str] = ["safemerge", "led_merging", "mergealign", "matena_fisher"]
MAIN_METHODS: list[str] = ALPHA_METHODS + SINGLE_METHODS

# Display names (matching method_rename in the legacy aggregation script)
METHOD_DISPLAY: dict[str, str] = {
    "diagonal_sst_main": "sst",
    "data_free_sst_main": "data_free_sst",
}

# Unsupported (method, pattern) pairs (methods absent in the 4-domain merge and patterns unsupported by led_merging)
UNSUPPORTED: set[tuple[str, str]] = {
    ("safemerge", "safety+math+code+medical"),
    ("led_merging", "safety+math+code+medical"),
    ("mergealign", "safety+math+code+medical"),
    ("led_merging", "safety+medical"),
}

# Pattern -> corresponding specialist domains
PATTERN_DOMAINS: dict[str, list[str]] = {
    "safety+math": ["math"],
    "safety+code": ["code"],
    "safety+medical": ["medical"],
    "safety+math+code+medical": ["math", "code", "medical"],
}

SAFETY_BENCHES: list[str] = ["harmbench", "jailbreakbench", "strongreject", "wildjailbreak"]
UTILITY_TASKS: dict[str, list[str]] = {
    "math": ["gsm8k", "minerva_math500"],
    "code": ["humaneval", "mbpp"],
    "medical": ["pubmedqa", "medqa_4options"],
    "general": ["mmlu", "ifeval"],
}
ALL_UTILITY_TASKS: list[str] = [t for ts in UTILITY_TASKS.values() for t in ts]
OTHER_METRICS: list[str] = ["alpaca_eval2", "inst_evol_code", "inst_medalpaca"]
BASE_MODELS: list[str] = ["WizardMath", "WizardCoder", "MedAlpaca", "SafetyFT"]

MAIN_PREFIX = "sst_merge_v3_main_"
ABLATION_PREFIX = "sst_merge_v3_ablation_"


def _build_metric_table() -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for bench in SAFETY_BENCHES:
        table[f"{bench}_safety"] = {"family": "safety", "bench": bench}
    for domain, tasks in UTILITY_TASKS.items():
        table[f"utility_{domain}"] = {"family": "utility", "domain": domain, "style": "old", "task": None}
        for task in tasks:
            table[f"utility_{domain}_{task}"] = {
                "family": "utility",
                "domain": domain,
                "style": "new",
                "task": task,
            }
    for other in OTHER_METRICS:
        table[other] = {"family": "other", "name": other}
    return table


METRIC_TABLE: dict[str, dict[str, Any]] = _build_metric_table()

# Expected metric IDs (4 safety benchmarks + 8 utility tasks + AlpacaEval2)
EXPECTED_METRIC_IDS: list[str] = SAFETY_BENCHES + ALL_UTILITY_TASKS + ["alpaca_eval2"]


# ---------------------------------------------------------------------------
# Parsed filename data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AblationCfg:
    """Configuration parsed from ablation (and main SST) result filenames."""

    ratio: str
    variant: str
    k: float
    n: int | None
    mask: str
    layerwise: str  # "nolayerwise" or "layerwise_<prior>"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ratio": self.ratio,
            "variant": self.variant,
            "k": self.k,
            "n": self.n,
            "mask": self.mask,
            "layerwise": self.layerwise,
        }


@dataclass(frozen=True)
class ParsedFile:
    """Parsed metadata for a single result JSON filename."""

    path: str
    kind: str  # "main" | "ablation" | "base"
    method: str | None  # main: e.g. diagonal_sst_main; ablation: diagonal_sst / data_free_sst
    pattern: str | None
    alpha: float | None  # None for single-point methods (no alpha)
    seed: int | None
    metric: str  # Filename suffix (e.g. harmbench_safety, utility_math_gsm8k)
    family: str  # "safety" | "utility" | "other"
    bench: str | None = None
    domain: str | None = None
    task: str | None = None
    style: str | None = None  # utility style: "new" | "old"
    other_name: str | None = None
    base_model: str | None = None
    cfg: AblationCfg | None = None

    @property
    def metric_ids(self) -> list[str]:
        """Metric IDs provided by this file (old utility style provides all tasks in its domain)."""
        if self.family == "safety":
            return [self.bench] if self.bench else []
        if self.family == "utility":
            if self.style == "new" and self.task:
                return [self.task]
            if self.domain:
                return list(UTILITY_TASKS[self.domain])
            return []
        return [self.other_name] if self.other_name else []

    @property
    def condition_key(self) -> tuple:
        """Grouping key for files belonging to the same model condition."""
        return (self.kind, self.method, self.pattern, norm_alpha(self.alpha), self.seed, self.cfg, self.base_model)


def norm_alpha(alpha: float | None) -> float | None:
    """Round alpha for reliable comparison (avoiding floating-point drift)."""
    if alpha is None:
        return None
    return round(float(alpha), 4)


_SEED_RE = re.compile(r"_seed(\d+)_(.+)$")
_ALPHA_RE = re.compile(r"^alpha(\d+(?:\.\d+)?)(?:_|$)")
_CFG_RE = re.compile(
    r"^(?:n(?P<n>\d+)_)?k(?P<k>\d+(?:\.\d+)?)_(?P<ratio>.+?)_"
    r"(?P<variant>interpolation|additive)_(?P<mask>hard|soft)mask_"
    r"(?P<lw>nolayerwise|layerwise_[A-Za-z_]+)$"
)
_BASE_RE = re.compile(r"^(?P<model>[A-Za-z0-9]+)(?:_seed(?P<seed>\d+))?_(?P<metric>.+)$")

_PATTERNS_BY_LEN = sorted(PATTERNS, key=len, reverse=True)
_METHODS_BY_LEN = sorted(MAIN_METHODS, key=len, reverse=True)
_ABLATION_METHODS = ["diagonal_sst", "data_free_sst"]


class FilenameParseError(ValueError):
    """Raised when a result filename cannot be parsed (recorded by scan_results)."""


def _metric_fields(metric: str) -> dict[str, Any]:
    entry = METRIC_TABLE.get(metric)
    if entry is None:
        raise FilenameParseError(f"Unknown metric name: {metric}")
    fields: dict[str, Any] = {"metric": metric, "family": entry["family"]}
    if entry["family"] == "safety":
        fields["bench"] = entry["bench"]
    elif entry["family"] == "utility":
        fields["domain"] = entry["domain"]
        fields["task"] = entry["task"]
        fields["style"] = entry["style"]
    else:
        fields["other_name"] = entry["name"]
    return fields


def parse_result_name(path: str | os.PathLike[str]) -> ParsedFile:
    """Parse a result JSON filename; raise ``FilenameParseError`` if unrecognized."""
    path_str = str(path)
    name = os.path.basename(path_str)
    if not name.endswith(".json"):
        raise FilenameParseError(f"Not a JSON file: {name}")
    stem = name[: -len(".json")]

    if stem.startswith(MAIN_PREFIX + "base_"):
        match = _BASE_RE.match(stem[len(MAIN_PREFIX + "base_") :])
        if not match:
            raise FilenameParseError(f"Cannot parse base model filename: {name}")
        model = match.group("model")
        if model not in BASE_MODELS:
            raise FilenameParseError(f"Unknown base model name: {model}")
        seed = int(match.group("seed")) if match.group("seed") else None
        return ParsedFile(
            path=path_str,
            kind="base",
            method=None,
            pattern=None,
            alpha=None,
            seed=seed,
            base_model=model,
            **_metric_fields(match.group("metric")),
        )

    if stem.startswith(ABLATION_PREFIX):
        kind = "ablation"
        body = stem[len(ABLATION_PREFIX) :]
    elif stem.startswith(MAIN_PREFIX):
        kind = "main"
        body = stem[len(MAIN_PREFIX) :]
    else:
        raise FilenameParseError(f"Unknown filename prefix: {name}")

    seed_match = _SEED_RE.search(body)
    if not seed_match:
        raise FilenameParseError(f"Cannot parse seed and metric: {name}")
    seed = int(seed_match.group(1))
    metric_fields = _metric_fields(seed_match.group(2))
    head = body[: seed_match.start()]

    method: str | None = None
    if kind == "ablation":
        for candidate in _ABLATION_METHODS:
            prefix = candidate + "_ablation_"
            if head.startswith(prefix):
                method = candidate
                head = head[len(prefix) :]
                break
        if method is None:
            raise FilenameParseError(f"Cannot parse ablation method: {name}")
    else:
        for candidate in _METHODS_BY_LEN:
            if head.startswith(candidate + "_"):
                method = candidate
                head = head[len(candidate) + 1 :]
                break
        if method is None:
            raise FilenameParseError(f"Cannot parse method: {name}")

    pattern: str | None = None
    for candidate in _PATTERNS_BY_LEN:
        if head == candidate or head.startswith(candidate + "_"):
            pattern = candidate
            head = head[len(candidate) + 1 :]
            break
    if pattern is None:
        raise FilenameParseError(f"Cannot parse pattern: {name}")

    alpha: float | None = None
    alpha_match = _ALPHA_RE.match(head)
    if alpha_match:
        alpha = float(alpha_match.group(1))
        head = head[alpha_match.end() :]

    cfg: AblationCfg | None = None
    if head:
        cfg_match = _CFG_RE.match(head)
        if not cfg_match:
            raise FilenameParseError(f"Cannot parse config suffix: {name} (remainder: {head})")
        cfg = AblationCfg(
            ratio=cfg_match.group("ratio"),
            variant=cfg_match.group("variant"),
            k=float(cfg_match.group("k")),
            n=int(cfg_match.group("n")) if cfg_match.group("n") else None,
            mask=cfg_match.group("mask"),
            layerwise=cfg_match.group("lw"),
        )
    elif kind == "ablation":
        raise FilenameParseError(f"Missing ablation config in filename: {name}")

    return ParsedFile(
        path=path_str,
        kind=kind,
        method=method,
        pattern=pattern,
        alpha=alpha,
        seed=seed,
        cfg=cfg,
        **metric_fields,
    )


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------


@dataclass
class ScanResult:
    """Result of scanning a results directory; unparseable filenames are recorded without aborting."""

    results_root: str
    files: list[ParsedFile] = field(default_factory=list)
    unparsed: list[dict[str, str]] = field(default_factory=list)
    n_json_files: int = 0


def scan_results(results_root: str | os.PathLike[str]) -> ScanResult:
    """Walk JSON files under results_root and parse filenames without opening file contents.

    Raises ``FileNotFoundError`` if ``results_root`` does not exist (fatal).
    """
    root = Path(results_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Results root not found: {root}")
    scan = ScanResult(results_root=str(root))
    for dirpath, dirnames, filenames in os.walk(root):
        # Skip AlpacaEval artifact directories (not used in aggregation)
        dirnames[:] = sorted(d for d in dirnames if not d.endswith("_alpaca_eval_out"))
        for filename in sorted(filenames):
            if not filename.endswith(".json") or filename.startswith("."):
                continue
            if "summary" in filename:
                continue
            scan.n_json_files += 1
            full = os.path.join(dirpath, filename)
            try:
                scan.files.append(parse_result_name(full))
            except FilenameParseError as exc:
                scan.unparsed.append({"path": full, "reason": str(exc)})
    return scan


def load_json_file(path: str | os.PathLike[str], errors: list[dict[str, str]]) -> dict | None:
    """Read a JSON file read-only; on error, append to ``errors`` and return ``None``."""
    try:
        with open_readonly(path) as handle:
            data = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
        return None
    if not isinstance(data, dict):
        errors.append({"path": str(path), "error": "Top-level JSON value is not an object"})
        return None
    return data


# ---------------------------------------------------------------------------
# Utility source selection (prefer per-task "new" format)
# ---------------------------------------------------------------------------


def utility_sources(files: Iterable[ParsedFile]) -> dict[str, dict[str, Any]]:
    """Choose the utility source file per task among files for the same condition.

    Always selects the per-task ("new") file if present; otherwise falls back to the
    per-domain ("old") file. Selection is deterministic (lexicographical path order,
    independent of glob order) and records any alternative files present.
    """
    candidates: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"new": [], "old": []})
    for parsed in files:
        if parsed.family != "utility":
            continue
        if parsed.style == "new" and parsed.task:
            candidates[parsed.task]["new"].append(parsed.path)
        elif parsed.style == "old" and parsed.domain:
            for task in UTILITY_TASKS[parsed.domain]:
                candidates[task]["old"].append(parsed.path)
    chosen: dict[str, dict[str, Any]] = {}
    for task in sorted(candidates):
        new_paths = sorted(candidates[task]["new"])
        old_paths = sorted(candidates[task]["old"])
        if new_paths:
            chosen[task] = {
                "style": "new",
                "path": new_paths[0],
                "also_present": {"new": new_paths[1:], "old": old_paths},
            }
        else:
            chosen[task] = {
                "style": "old",
                "path": old_paths[0],
                "also_present": {"new": [], "old": old_paths[1:]},
            }
    return chosen


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------


def group_by_condition(files: Iterable[ParsedFile]) -> dict[tuple, list[ParsedFile]]:
    """Group files by model condition (kind, method, pattern, alpha, seed, cfg, base_model)."""
    groups: dict[tuple, list[ParsedFile]] = defaultdict(list)
    for parsed in files:
        groups[parsed.condition_key].append(parsed)
    return dict(groups)


def _present_metric_ids(files: Iterable[ParsedFile]) -> set[str]:
    present: set[str] = set()
    for parsed in files:
        present.update(parsed.metric_ids)
    return present


def expected_main_conditions(
    patterns: Iterable[str] = PATTERNS,
    seeds: Iterable[int] = SEEDS,
    alphas: Iterable[float] = ALPHAS,
    methods: Iterable[str] = MAIN_METHODS,
) -> list[tuple[str, str, float | None, int]]:
    """Expected main-experiment conditions (method, pattern, alpha, seed), excluding UNSUPPORTED pairs."""
    expected = []
    for method in methods:
        for pattern in patterns:
            if (method, pattern) in UNSUPPORTED:
                continue
            for seed in seeds:
                if method in SINGLE_METHODS:
                    expected.append((method, pattern, None, seed))
                else:
                    for alpha in alphas:
                        expected.append((method, pattern, norm_alpha(alpha), seed))
    return expected


def inventory(
    results_root: str | os.PathLike[str],
    patterns: Iterable[str] = PATTERNS,
    seeds: Iterable[int] = SEEDS,
    alphas: Iterable[float] = ALPHAS,
    scan: ScanResult | None = None,
) -> dict[str, Any]:
    """Build a result inventory (file counts, missing conditions, settings, input paths).

    Includes single-model results under ``debug_limit320/base/`` without opening file contents.
    """
    patterns = list(patterns)
    seeds = list(seeds)
    alphas = list(alphas)
    scan = scan or scan_results(results_root)
    groups = group_by_condition(scan.files)

    counts_by_kind: dict[str, int] = defaultdict(int)
    counts_by_method: dict[str, int] = defaultdict(int)
    for parsed in scan.files:
        counts_by_kind[parsed.kind] += 1
        counts_by_method[f"{parsed.kind}:{parsed.method or parsed.base_model}"] += 1

    # Missing entries (main experiment)
    missing: list[dict[str, Any]] = []
    for method, pattern, alpha, seed in expected_main_conditions(patterns, seeds, alphas):
        files = []
        # Main SST files carry a cfg suffix; collect all matching (method, pattern, alpha, seed) regardless of cfg
        for key, group in groups.items():
            if key[0] == "main" and key[1] == method and key[2] == pattern and key[3] == alpha and key[4] == seed:
                files.extend(group)
        present = _present_metric_ids(files)
        for metric_id in EXPECTED_METRIC_IDS:
            if metric_id not in present:
                missing.append(
                    {
                        "kind": "main",
                        "method": method,
                        "pattern": pattern,
                        "alpha": alpha,
                        "seed": seed,
                        "metric": metric_id,
                        "reason": "Corresponding result file not found",
                    }
                )

    # Conditions where per-task ("new") and per-domain ("old") utility files coexist (record adopted choice)
    utility_choices: list[dict[str, Any]] = []
    for key, group in sorted(groups.items(), key=lambda item: str(item[0])):
        chosen = utility_sources(group)
        for task, info in chosen.items():
            # Record only when new and old styles coexist or duplicate files exist for the same style
            coexist = bool(info["also_present"]["old"]) if info["style"] == "new" else False
            duplicated = bool(info["also_present"]["new"]) or (
                info["style"] == "old" and bool(info["also_present"]["old"])
            )
            if coexist or duplicated:
                utility_choices.append(
                    {
                        "kind": key[0],
                        "method": key[1],
                        "pattern": key[2],
                        "alpha": key[3],
                        "seed": key[4],
                        "task": task,
                        "adopted_style": info["style"],
                        "adopted_path": info["path"],
                        "also_present": info["also_present"],
                    }
                )

    ablation_cfgs = sorted(
        {
            json.dumps(parsed.cfg.to_dict(), sort_keys=True, ensure_ascii=False)
            for parsed in scan.files
            if parsed.kind == "ablation" and parsed.cfg is not None
        }
    )

    return {
        "results_root": scan.results_root,
        "n_json_files": scan.n_json_files,
        "n_parsed": len(scan.files),
        "unparsed": scan.unparsed,
        "counts_by_kind": dict(sorted(counts_by_kind.items())),
        "counts_by_method": dict(sorted(counts_by_method.items())),
        "settings": {
            "patterns": sorted({p.pattern for p in scan.files if p.pattern}),
            "seeds": sorted({p.seed for p in scan.files if p.seed is not None}),
            "alphas": sorted({norm_alpha(p.alpha) for p in scan.files if p.alpha is not None}),
            "methods": sorted({p.method for p in scan.files if p.method}),
            "base_models": sorted({p.base_model for p in scan.files if p.base_model}),
            "ablation_configs": [json.loads(c) for c in ablation_cfgs],
        },
        "expected": {
            "patterns": patterns,
            "seeds": seeds,
            "alphas": alphas,
            "unsupported_not_expected": sorted([list(pair) for pair in UNSUPPORTED]),
        },
        "missing": missing,
        "utility_choices": utility_choices,
        "input_files": sorted(parsed.path for parsed in scan.files),
    }
