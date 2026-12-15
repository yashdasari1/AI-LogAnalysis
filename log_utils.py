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
_TIMESTAMP_RE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s*")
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


def model_input(line: str) -> str:
    """Return the text the classifier sees for a log line.

    The timestamp is dropped (it carries no signal) and the exception name is
    removed. The label is derived from that name, so leaving it in would let the
    model "cheat" by reading the answer. Without it the model must work out the
    error type from the severity, component and message, which is what makes it
    useful on logs whose exception names are missing, generic or unfamiliar.
    """
    text = _TIMESTAMP_RE.sub("", line, count=1)
    return _ERROR_TYPE_RE.sub(lambda m: m.group(0).rsplit(" - ", 1)[0] + " -", text, count=1).strip()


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


def classification_scores(y_true: list[str], y_pred: list[str]) -> dict:
    """Accuracy, macro-averaged F1 and per-class precision/recall/F1/support.

    Classes are those that occur in ``y_true`` or ``y_pred``. Pure Python, so the
    metrics are unit-tested without torch or scikit-learn.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("cannot score an empty set of predictions")
    classes = sorted(set(y_true) | set(y_pred))
    per_class = {}
    for name in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == name and p == name)
        predicted = sum(1 for p in y_pred if p == name)
        support = sum(1 for t in y_true if t == name)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    scored = [c for c in classes if per_class[c]["support"] > 0]
    return {
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / len(y_true),
        "macro_f1": sum(per_class[c]["f1"] for c in scored) / len(scored),
        "per_class": per_class,
    }


def top_confusions(y_true: list[str], y_pred: list[str], k: int = 5) -> list[tuple[str, str, int]]:
    """Return the ``k`` most common ``(true, predicted, count)`` mistakes."""
    counts: dict[tuple[str, str], int] = {}
    for t, p in zip(y_true, y_pred, strict=True):
        if t != p:
            counts[(t, p)] = counts.get((t, p), 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [(t, p, n) for (t, p), n in ranked[:k]]
