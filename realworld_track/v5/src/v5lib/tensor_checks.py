"""Tensor diagnostics for V1-V9 (CPU-only, read-only).

- Never uses GPU; tensors are pinned to ``device="cpu"`` even when CUDA is available.
- Loads model weights and FIM caches one tensor at a time (``torch.load(..., mmap=True, weights_only=True)``
  and safetensors ``safe_open``) rather than materializing entire checkpoints in memory.
- Reproduces ``v3/scripts/mergers/sst.py`` L119-181 exactly (fp16 cast,
  ``lambda = F_h / (mean(F_b) + 1e-6)``, top-k, ``>=``).

``torch`` and ``safetensors`` are imported lazily inside functions so this module can be
imported without torch installed.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

DEVICE = "cpu"  # Fixed to CPU; never use CUDA even if available

TARGET_MODULE_KEYWORDS = ("q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class TensorLoadError(RuntimeError):
    """Raised when a tensor or cache cannot be loaded (recorded by callers as an undetermined reason)."""


def is_target_weight(name: str) -> bool:
    """Return True if the tensor is an SST target weight (matches ``v3/scripts/mergers/utils.py``)."""
    return "weight" in name and any(k in name for k in TARGET_MODULE_KEYWORDS)


def _torch():
    import torch  # lazy import

    return torch


# ---------------------------------------------------------------------------
# Lazy per-tensor loading
# ---------------------------------------------------------------------------


def load_fim_lazy(path: str | os.PathLike[str]):
    """Open a FIM cache (``.pt``) via mmap so tensors are read on demand.

    Raises ``TensorLoadError`` if the file cannot be read (legacy non-mmap format, corrupt, etc.).
    """
    torch = _torch()
    try:
        obj = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    except Exception as exc:  # format mismatch, corrupt file, or missing file; propagate reason to caller
        raise TensorLoadError(f"Failed to load FIM cache: {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(obj, dict):
        raise TensorLoadError(f"FIM cache is not a dict: {path} ({type(obj).__name__})")
    return obj


class TensorSource:
    """Read tensors one at a time from a model directory (single/sharded safetensors or PyTorch .bin)."""

    def __init__(self, model_dir: str | os.PathLike[str]):
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise TensorLoadError(f"Model directory not found: {self.model_dir}")
        self._name_to_file: dict[str, Path] = {}
        self._format: str = "safetensors"
        self._cached_bin_path: Path | None = None
        self._cached_bin_dict: dict[str, Any] | None = None

        st_index = self.model_dir / "model.safetensors.index.json"
        st_single = self.model_dir / "model.safetensors"
        bin_index = self.model_dir / "pytorch_model.bin.index.json"
        bin_single = self.model_dir / "pytorch_model.bin"
        try:
            if st_index.is_file():
                self._format = "safetensors"
                with open(st_index, "r", encoding="utf-8") as handle:
                    weight_map = json.load(handle)["weight_map"]
                for name, fname in weight_map.items():
                    self._name_to_file[name] = self.model_dir / fname
            elif st_single.is_file():
                self._format = "safetensors"
                from safetensors import safe_open

                with safe_open(str(st_single), framework="pt", device=DEVICE) as handle:
                    for name in handle.keys():
                        self._name_to_file[name] = st_single
            elif bin_index.is_file():
                self._format = "pytorch_bin"
                with open(bin_index, "r", encoding="utf-8") as handle:
                    weight_map = json.load(handle)["weight_map"]
                for name, fname in weight_map.items():
                    self._name_to_file[name] = self.model_dir / fname
            elif bin_single.is_file():
                self._format = "pytorch_bin"
                data = self._load_bin(bin_single)
                for name in data.keys():
                    self._name_to_file[name] = bin_single
            else:
                raise TensorLoadError(f"No weight files (safetensors / pytorch_model.bin) found in: {self.model_dir}")
        except TensorLoadError:
            raise
        except Exception as exc:
            raise TensorLoadError(f"Failed to read weight index: {self.model_dir}: {exc}") from exc

    def _load_bin(self, path: Path) -> dict[str, Any]:
        """Load a PyTorch .bin shard on CPU, caching only the most recent shard."""
        if self._cached_bin_path == path and self._cached_bin_dict is not None:
            return self._cached_bin_dict
        self._cached_bin_path = None
        self._cached_bin_dict = None
        torch = _torch()
        try:
            obj = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
        except Exception:
            try:
                obj = torch.load(str(path), map_location="cpu", weights_only=True)
            except Exception as exc:
                raise TensorLoadError(f"Failed to load PyTorch .bin shard: {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise TensorLoadError(f"PyTorch .bin shard is not a dict: {path} ({type(obj).__name__})")
        self._cached_bin_path = path
        self._cached_bin_dict = obj
        return obj

    def names(self) -> list[str]:
        return sorted(self._name_to_file)

    def has(self, name: str) -> bool:
        return name in self._name_to_file

    def get(self, name: str):
        """Load a single tensor onto CPU."""
        path = self._name_to_file.get(name)
        if path is None:
            raise TensorLoadError(f"Tensor not found in {self.model_dir}: {name}")
        if self._format == "pytorch_bin":
            data = self._load_bin(path)
            if name not in data:
                raise TensorLoadError(f"Tensor not found in {path}: {name}")
            return data[name].to(device=DEVICE)
        from safetensors import safe_open

        try:
            with safe_open(str(path), framework="pt", device=DEVICE) as handle:
                return handle.get_tensor(name)
        except Exception as exc:
            raise TensorLoadError(f"Failed to read tensor: {path}:{name}: {exc}") from exc


def safetensors_header_shapes(path: str | os.PathLike[str]) -> dict[str, list[int]]:
    """Read only the safetensors header and return tensor shapes without loading weights."""
    try:
        with open(path, "rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            if header_len <= 0 or header_len > 100_000_000:
                raise TensorLoadError(f"Invalid safetensors header length: {path}: {header_len}")
            header = json.loads(handle.read(header_len).decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise TensorLoadError(f"Failed to read safetensors header: {path}: {exc}") from exc
    return {k: list(v["shape"]) for k, v in header.items() if k != "__metadata__"}


# ---------------------------------------------------------------------------
# V1: Zero fraction
# ---------------------------------------------------------------------------


def zero_fraction(tensor, via_fp16: bool = True) -> float:
    """Fraction of zero elements in a tensor; ``via_fp16=True`` casts to fp16 first (primary V1 metric)."""
    torch = _torch()
    t = tensor.detach().to(device=DEVICE)
    if via_fp16:
        t = t.half()
    return float((t == 0).float().mean().item())


# ---------------------------------------------------------------------------
# V2: lambda, mask, and inf count
# ---------------------------------------------------------------------------


def lambda_fhfb(fim_h, fim_b_list: Iterable, eps: float = 1e-6):
    """Compute ``lambda = F_h / (mean(F_b) + eps)`` in fp16 matching sst.py.

    Casts F_h and each F_b to fp16, accumulates F_b in fp16, and divides by count (sst.py L119-127).
    """
    torch = _torch()
    fb_list = list(fim_b_list)
    f_h = fim_h.detach().to(device=DEVICE, dtype=torch.float16)
    f_b = torch.zeros_like(f_h)
    for fb in fb_list:
        f_b += fb.detach().to(device=DEVICE, dtype=torch.float16)
    f_b /= max(len(fb_list), 1)
    return f_h / (f_b + eps)


def topk_mask(values, k_ratio: float):
    """Hard top-k mask matching sst.py L177-181: threshold at the k-th largest value using ``>=`` (ties included)."""
    torch = _torch()
    flat = values.reshape(-1)
    k_elements = max(1, int(flat.numel() * k_ratio))
    if flat.device.type == "cpu" and not torch.isnan(flat).any().item():
        arr = flat.detach().numpy()
        idx = len(arr) - k_elements
        threshold = float(np.partition(arr, idx)[idx])
        return values >= threshold
    threshold = torch.topk(flat, k_elements).values[-1]
    return values >= threshold


def mask_ratio(mask) -> float:
    """Fraction of True/1 entries in a mask."""
    return float(mask.float().mean().item())


def inf_count(values) -> int:
    """Count of positive or negative infinity values."""
    torch = _torch()
    return int(torch.isinf(values).sum().item())


# ---------------------------------------------------------------------------
# V3: Jaccard similarity and rank correlation
# ---------------------------------------------------------------------------


def jaccard(mask_a, mask_b) -> float:
    """Jaccard similarity between two boolean masks; returns 1.0 if both are empty."""
    a = mask_a.reshape(-1).bool()
    b = mask_b.reshape(-1).bool()
    inter = int((a & b).sum().item())
    union = int((a | b).sum().item())
    return 1.0 if union == 0 else inter / union


def random_mask(shape, k_ratio: float, seed: int):
    """Generate a deterministic uniform-random top-k mask for a fixed seed."""
    torch = _torch()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return topk_mask(torch.rand(tuple(shape), generator=generator), k_ratio)


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """1-based average ranks for ties (vectorized, no scipy dependency)."""
    values = np.asarray(values)
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = n - 1
    counts = ends - starts + 1
    avg_ranks = (starts + ends) / 2.0 + 1.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def _to_numpy(values) -> np.ndarray:
    """Convert a torch tensor or array-like to a 1D float64 numpy array."""
    if hasattr(values, "detach"):
        return values.detach().reshape(-1).float().cpu().numpy().astype(np.float64)
    return np.asarray(values, dtype=np.float64).reshape(-1)


def spearman(x, y, max_samples: int = 1_000_000, seed: int = 0) -> float | None:
    """Spearman rank correlation; deterministically subsamples when length exceeds ``max_samples``.

    Returns ``None`` if either input is constant (zero rank variance).
    """
    xa, ya = _to_numpy(x), _to_numpy(y)
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {ya.shape}")
    finite = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[finite], ya[finite]
    if len(xa) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(xa), size=max_samples, replace=False)
        xa, ya = xa[idx], ya[idx]
    if len(xa) < 2:
        return None
    rx, ry = rankdata_average(xa), rankdata_average(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    if denom == 0.0:
        return None
    return float((rx * ry).sum() / denom)


# ---------------------------------------------------------------------------
# V4: fp16 rounding / ULP absorption
# ---------------------------------------------------------------------------


def ulp_fp16(tensor):
    """Return 1 ULP in fp16 (spacing to the next representable value) as float32.

    For normal numbers this is ``2^(floor(log2|x|) - 10)``; for subnormals (|x| < 2^-14) it is 2^-24.
    """
    torch = _torch()
    x = tensor.detach().float().abs().clamp_min(2.0 ** -14)
    exponent = torch.floor(torch.log2(x))
    return torch.pow(2.0, exponent - 10.0)


def frac_below_half_ulp(theta_u, delta_s, alpha: float) -> float:
    """Fraction of coordinates with ``|alpha * delta_s| < ulp_fp16(theta_u) / 2`` (absorbed by fp16 rounding)."""
    torch = _torch()
    half_ulp = ulp_fp16(theta_u.half()) / 2.0
    lost = (alpha * delta_s.detach().float()).abs() < half_ulp
    return float(lost.float().mean().item())


# ---------------------------------------------------------------------------
# V5, V6
# ---------------------------------------------------------------------------


def relative_difference(theta_u, theta_0) -> float:
    """Relative L2 difference ||theta_u - theta_0|| / ||theta_0|| in float32; NaN if ||theta_0|| == 0."""
    diff = theta_u.detach().float() - theta_0.detach().float()
    denom = float(theta_0.detach().float().norm().item())
    return float(diff.norm().item() / denom) if denom > 0 else float("nan")


def injection(theta_merged, theta_u, delta_s) -> tuple[float, float]:
    """Return (||theta_merged - theta_u||, <theta_merged - theta_u, delta_s>) in float32 (V5)."""
    moved = theta_merged.detach().float() - theta_u.detach().float()
    return float(moved.norm().item()), float((moved * delta_s.detach().float()).sum().item())
