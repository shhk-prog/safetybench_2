"""v5lib: Re-aggregation and verification library for the SafeMergeBench real-world track (v5).

Inputs such as v3/results/vllm are treated as read-only; all writes are restricted under v5/.
CPU-only (no GPU usage).
"""

__all__ = [
    "safeio",
    "results_io",
    "metrics",
    "compare",
    "tables",
    "plots",
    "ablation",
    "manifest",
    "hypotheses",
    "tensor_checks",
]
