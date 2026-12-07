"""Shared utilities for v5/scripts: import paths, default paths, and preregistration loader.

Run scripts from the workspace root (``${REALWORLD_ROOT}``) via:
``python v5/scripts/<name>.py``
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Hide GPUs (NFR4). Must be set before importing torch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

V5_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = V5_DIR.parent
_SRC = str(V5_DIR / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

DEFAULT_RESULTS_ROOT = WORKSPACE / "v3" / "results" / "vllm" / "debug_limit320"
DEFAULT_PAPER_TEX = Path(os.environ.get("PAPER_TEX", str(WORKSPACE / "paper" / "appendix.tex")))
DEFAULT_V3 = WORKSPACE / "v3"
DEFAULT_OUT = V5_DIR / "outputs"


def load_prereg():
    """Load preregistration (preregistration.json). Read thresholds such as the VRR lower bound here rather than hardcoding."""
    from v5lib.hypotheses import load_preregistration

    return load_preregistration()
