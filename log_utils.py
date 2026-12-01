# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
"""Dependency-free helpers shared by the training and analysis scripts.

Nothing in this module imports torch or transformers, so it is cheap to import
and easy to unit test.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

# Hard cap on characters kept per log line. BERT only sees ``MAX_LENGTH`` tokens
# anyway, and the cap stops a single huge line from exhausting memory.
MAX_LINE_CHARS = 4096

_ERROR_TYPE_RE = re.compile(r"(ERROR|WARNING) \[[^\]]*\] - (\w+):")
_DETAILS_RE = re.compile(
    r"(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) "
    r"(?P<severity>ERROR|WARNING) \[(?P<component>[^\]]*)\] - (?P<exception>\w+):"
)


def extract_error_type(line: str) -> str | None:
    """Return ``SEVERITY_ExceptionName`` for a log line, or ``None``."""
    match = _ERROR_TYPE_RE.search(line)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return None


def extract_error_details(line: str) -> dict | None:
    """Return timestamp, severity, component and exception of a log line."""
    match = _DETAILS_RE.match(line)
    if match:
        return match.groupdict()
    return None


def sanitize_for_display(text: str) -> str:
    """Replace control characters (ANSI escapes, CR, NUL, ...) with ``?``.

    Log files are untrusted input. Printing them raw would let a crafted log
    rewrite or hide terminal output.
    """
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def is_error_line(line: str) -> bool:
    return "ERROR" in line or "WARNING" in line


def read_log_lines(path: str | Path, max_line_chars: int = MAX_LINE_CHARS) -> Iterator[str]:
    """Yield stripped ERROR/WARNING lines from ``path``.

    Reads in bounded chunks, so a file without newlines cannot exhaust memory,
    and replaces undecodable bytes instead of crashing.
    """
    with open(path, encoding="utf-8", errors="replace") as handle:
        while True:
            line = handle.readline(max_line_chars + 1)
            if not line:
                break
            if len(line) > max_line_chars and not line.endswith("\n"):
                # Over-long line: keep the head, discard the rest of the line.
                line = line[:max_line_chars]
                while True:
                    rest = handle.readline(max_line_chars + 1)
                    if not rest or rest.endswith("\n"):
                        break
            line = line.strip()
            if line and is_error_line(line):
                yield line


def load_error_types(path: str | Path) -> list[str]:
    """Read one error type per line; ignore blank lines and ``#`` comments."""
    types: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line and not line.startswith("#"):
                types.append(line)
    if not types:
        raise ValueError(f"No error types found in {path}")
    duplicates = {t for t in types if types.count(t) > 1}
    if duplicates:
        raise ValueError(f"Duplicate error types in {path}: {sorted(duplicates)}")
    return types
