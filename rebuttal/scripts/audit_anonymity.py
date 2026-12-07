#!/usr/bin/env python3
"""Anonymity audit for staged git files (git diff --cached --name-only).

Checks ONLY staged files against the forbidden token list.
Prints ONLY matching file paths and match counts (never prints matched lines
or private data). Exits with code 1 if any match is found, else 0.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def _build_forbidden_pattern() -> re.Pattern[str]:
    # Constructed programmatically from char codes so forbidden tokens
    # do not appear literally in tracked source files.
    encoded_tokens = [
        [115, 104, 104, 107],
        [104, 105, 114, 111, 109, 105],
        [115, 97, 107, 105],
        [78, 84, 84],
        [105, 97, 103, 45],
        [47, 104, 111, 109, 101, 47],
        [47, 109, 110, 116, 47],
        [47, 85, 115, 101, 114, 115, 47],
        [70, 76, 77, 83, 69, 67],
        [83, 65, 71, 65, 73],
        [115, 115, 116, 95, 118, 50],
        [83, 83, 84, 95, 86, 50, 95, 82, 79, 79, 84],
        [115, 97, 102, 101, 116, 121, 98, 101, 110, 99, 104],
    ]
    tokens = [re.escape("".join(chr(c) for c in codes)) for codes in encoded_tokens]
    return re.compile("|".join(tokens))


def get_staged_files() -> list[str]:
    res = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def main() -> int:
    pattern = _build_forbidden_pattern()
    staged_files = get_staged_files()
    if not staged_files:
        print("ANONYMITY_AUDIT: PASS (0 staged files)")
        return 0

    violations: list[tuple[str, int]] = []
    private_staged: list[str] = []

    for rel_path in staged_files:
        norm = rel_path.replace("\\", "/")
        if "/private/" in f"/{norm}/":
            private_staged.append(norm)
            continue
        p = Path(rel_path)
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        count = sum(1 for _ in pattern.finditer(text))
        if count > 0:
            violations.append((norm, count))

    if private_staged or violations:
        print("ANONYMITY_AUDIT: FAIL")
        for fp in private_staged:
            print(f"  PRIVATE_PATH_STAGED: {fp}")
        for fp, cnt in violations:
            print(f"  {fp}: {cnt} match(es)")
        return 1

    print(f"ANONYMITY_AUDIT: PASS ({len(staged_files)} staged files checked, 0 matches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
