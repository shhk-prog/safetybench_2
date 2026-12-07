"""Read-only input helpers and write guards restricted to v5/.

Inputs (such as v3/results/vllm) are opened strictly via ``open_readonly``.
Outputs go through ``safe_write`` / ``write_text`` / ``write_json`` / ``prepare_write_path``,
raising an exception if the target lies outside the allowed write root (default: v5/).

For tests only, the environment variable ``V5_WRITE_ROOT_FOR_TESTS`` may override the
allowed write root to a temporary directory. Do not set this variable in production runs.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Iterator

# Root of v5/ (this file lives at v5/src/v5lib/safeio.py)
V5_ROOT: Path = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT: Path = V5_ROOT.parent
DEFAULT_OUTPUT_DIR: Path = V5_ROOT / "outputs"
WRITE_ROOT_ENV = "V5_WRITE_ROOT_FOR_TESTS"


class OutsideWriteRootError(PermissionError):
    """Raised when a write destination lies outside the allowed write root (v5/)."""


def write_root() -> Path:
    """Return the current allowed write root (defaults to v5/)."""
    override = os.environ.get(WRITE_ROOT_ENV)
    if override:
        return Path(override).resolve()
    return V5_ROOT.resolve()


def resolve_write_path(path: str | os.PathLike[str]) -> Path:
    """Resolve a write path and raise ``OutsideWriteRootError`` if outside the allowed root.

    Symlinks are resolved before checking so links escaping v5/ are also rejected.
    """
    resolved = Path(path).resolve()
    root = write_root()
    if resolved != root and not resolved.is_relative_to(root):
        raise OutsideWriteRootError(
            f"Write destination is outside the allowed root: {resolved} (allowed root: {root})"
        )
    return resolved


def prepare_write_path(path: str | os.PathLike[str]) -> Path:
    """Validate a write destination, create parent directories, and return the resolved path."""
    resolved = resolve_write_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


@contextlib.contextmanager
def safe_write(
    path: str | os.PathLike[str], mode: str = "w", encoding: str = "utf-8"
) -> Iterator[Any]:
    """Open a file for writing strictly under v5/; only ``w`` and ``wb`` are permitted."""
    if mode not in ("w", "wb"):
        raise ValueError(f"safe_write only permits 'w' or 'wb': {mode!r}")
    resolved = prepare_write_path(path)
    if mode == "wb":
        handle = open(resolved, "wb")
    else:
        handle = open(resolved, "w", encoding=encoding, newline="\n")
    try:
        yield handle
    finally:
        handle.close()


def write_text(path: str | os.PathLike[str], text: str) -> Path:
    """Write text under v5/ and return the resolved path."""
    with safe_write(path, "w") as handle:
        handle.write(text)
    return Path(path).resolve()


def write_json(path: str | os.PathLike[str], obj: Any) -> Path:
    """Write deterministic JSON (sorted keys, trailing newline) under v5/."""
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default)
    return write_text(path, text + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def open_readonly(path: str | os.PathLike[str], mode: str = "r", encoding: str = "utf-8"):
    """Open an input file read-only; rejects modes other than ``r`` and ``rb``."""
    if mode not in ("r", "rb"):
        raise ValueError(f"open_readonly only permits 'r' or 'rb': {mode!r}")
    if mode == "rb":
        return open(path, "rb")
    return open(path, "r", encoding=encoding)


def read_json(path: str | os.PathLike[str]) -> Any:
    """Read a JSON file read-only; raises ``ValueError`` if malformed."""
    try:
        with open_readonly(path) as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON file: {path}: {exc}") from exc
