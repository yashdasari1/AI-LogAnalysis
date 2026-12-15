# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
from collections import Counter
from pathlib import Path

from evaluate import load_labelled
from generate_dataset import TEMPLATES, generate
from log_utils import extract_error_type, load_error_types, model_input

ROOT = Path(__file__).resolve().parent.parent
ERROR_TYPES = load_error_types(ROOT / "error_types.txt")


def test_every_label_has_three_templates():
    assert set(TEMPLATES) == set(ERROR_TYPES)
    for label, (components, templates) in TEMPLATES.items():
        assert components, label
        assert len(templates) == 3, label


def test_generation_is_deterministic_and_matches_committed_data():
    train, test = generate(ERROR_TYPES)
    assert generate(ERROR_TYPES) == (train, test)
    committed_train = (ROOT / "data" / "train.txt").read_text(encoding="utf-8").splitlines()
    committed_test = (ROOT / "data" / "test.txt").read_text(encoding="utf-8").splitlines()
    assert committed_train == train, "data/ is stale: run python generate_dataset.py"
    assert committed_test == test, "data/ is stale: run python generate_dataset.py"


def test_every_label_is_covered_and_parseable():
    train, test = generate(ERROR_TYPES)
    for lines, minimum in ((train, 30), (test, 10)):
        counts = Counter(extract_error_type(line) for line in lines)
        assert set(counts) == set(ERROR_TYPES)
        assert min(counts.values()) >= minimum


def test_test_set_uses_only_held_out_phrasings():
    train, test = generate(ERROR_TYPES)
    train_inputs = {model_input(line) for line in train}
    assert not train_inputs & {model_input(line) for line in test}


def test_load_labelled_skips_unknown_types(tmp_path):
    log = tmp_path / "x.log"
    log.write_text(
        "2025-01-25 08:00:00 ERROR [A] - IOException: disk\n"
        "2025-01-25 08:00:01 ERROR [A] - MadeUpException: nope\n"
        "plain info line\n",
        encoding="utf-8",
    )
    lines, labels = load_labelled(log, ERROR_TYPES)
    assert labels == ["ERROR_IOException"]
    assert len(lines) == 1
