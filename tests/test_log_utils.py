# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
import py_compile
from pathlib import Path

import pytest

from log_utils import (
    classification_scores,
    extract_error_details,
    extract_error_type,
    load_error_types,
    model_input,
    read_log_lines,
    sanitize_for_display,
    top_confusions,
)

ROOT = Path(__file__).resolve().parent.parent
LINE = "2025-01-25 16:05:00 ERROR [DatabaseConnection] - SQLTimeoutException: timed out"


def test_extract_error_type():
    assert extract_error_type(LINE) == "ERROR_SQLTimeoutException"
    warning = "2025-01-25 13:46:01 WARNING [M] - MemoryLowWarning: x"
    assert extract_error_type(warning) == "WARNING_MemoryLowWarning"
    assert extract_error_type("2025-01-25 13:45:23 Line 1 Compiled") is None


def test_extract_error_details():
    details = extract_error_details(LINE)
    assert details == {
        "timestamp": "2025-01-25 16:05:00",
        "severity": "ERROR",
        "component": "DatabaseConnection",
        "exception": "SQLTimeoutException",
    }
    assert extract_error_details("not a log line") is None


def test_sanitize_strips_control_characters():
    assert sanitize_for_display("a\x1b[31mred\x1b[0m\r\nb") == "a?[31mred?[0m??b"
    assert sanitize_for_display("plain text 123") == "plain text 123"


def test_read_log_lines_filters_and_strips(tmp_path):
    log = tmp_path / "a.log"
    log.write_text(f"info line\n{LINE}\n\n  WARNING [x] - Y: z  \n", encoding="utf-8")
    assert list(read_log_lines(log)) == [LINE, "WARNING [x] - Y: z"]


def test_read_log_lines_caps_long_lines_and_survives_bad_bytes(tmp_path):
    log = tmp_path / "b.log"
    log.write_bytes(b"ERROR " + b"A" * 50_000 + b"\nERROR \xff\xfe ok\n")
    lines = list(read_log_lines(log, max_line_chars=100))
    assert len(lines) == 2
    assert len(lines[0]) <= 100
    assert lines[1].endswith("ok")


def test_load_error_types(tmp_path):
    good = tmp_path / "t.txt"
    good.write_text("# comment\nERROR_A\n\nERROR_B\n", encoding="utf-8")
    assert load_error_types(good) == ["ERROR_A", "ERROR_B"]

    dup = tmp_path / "dup.txt"
    dup.write_text("ERROR_A\nERROR_A\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_error_types(dup)

    empty = tmp_path / "empty.txt"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_error_types(empty)


def test_repository_error_types_are_valid():
    types = load_error_types(ROOT / "error_types.txt")
    assert len(types) == 74


@pytest.mark.parametrize("name", [p.name for p in ROOT.glob("*.py")])
def test_python_files_compile(name):
    py_compile.compile(str(ROOT / name), doraise=True)


def test_model_input_hides_timestamp_and_label():
    assert model_input(LINE) == "ERROR [DatabaseConnection] - timed out"
    iso = "2025-01-25T16:05:00.123 WARNING [M] - MemoryLowWarning: low"
    assert model_input(iso) == "WARNING [M] - low"
    assert model_input("ERROR something broke") == "ERROR something broke"


def test_classification_scores():
    y_true = ["A", "A", "B", "C"]
    y_pred = ["A", "B", "B", "B"]
    scores = classification_scores(y_true, y_pred)
    assert scores["accuracy"] == pytest.approx(0.5)
    assert scores["per_class"]["A"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }
    assert scores["per_class"]["B"]["precision"] == pytest.approx(1 / 3)
    assert scores["per_class"]["C"]["f1"] == 0.0
    assert scores["macro_f1"] == pytest.approx((2 / 3 + 0.5 + 0.0) / 3)
    with pytest.raises(ValueError):
        classification_scores(["A"], [])
    with pytest.raises(ValueError):
        classification_scores([], [])


def test_top_confusions():
    y_true = ["A", "A", "A", "B", "B"]
    y_pred = ["B", "B", "A", "A", "B"]
    assert top_confusions(y_true, y_pred) == [("A", "B", 2), ("B", "A", 1)]
    assert top_confusions(y_true, y_pred, k=1) == [("A", "B", 2)]
