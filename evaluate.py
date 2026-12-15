# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
"""Score a classifier on the held-out test set.

    python evaluate.py                 # the fine-tuned BERT model in ./trained_model
    python evaluate.py --baseline      # TF-IDF + logistic regression, no GPU or download needed

Both see the same input: the log line without its timestamp and exception name
(see ``log_utils.model_input``), so the label is never visible to the model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from log_utils import (
    classification_scores,
    extract_error_type,
    load_error_types,
    model_input,
    read_log_lines,
    top_confusions,
)

DEFAULT_TRAIN = Path("data/train.txt")
DEFAULT_TEST = Path("data/test.txt")


def load_labelled(path, error_types) -> tuple[list[str], list[str]]:
    """Return ``(lines, labels)`` for lines whose label is in ``error_types``."""
    known = set(error_types)
    lines, labels = [], []
    for line in read_log_lines(path):
        label = extract_error_type(line)
        if label in known:
            lines.append(line)
            labels.append(label)
    if not lines:
        raise ValueError(f"No labelled lines with known error types in {path}")
    return lines, labels


def predict_bert(model_dir, lines, batch_size):
    from log_classifier import load_model, predict  # imported lazily: needs torch

    model, tokenizer, error_types = load_model(model_dir)
    return [label for label, _ in predict(model, tokenizer, error_types, lines, batch_size)]


def predict_baseline(train_file, error_types, lines):
    """TF-IDF over word and character n-grams + logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union

    train_lines, train_labels = load_labelled(train_file, error_types)
    features = make_union(
        TfidfVectorizer(preprocessor=model_input, ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(preprocessor=model_input, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    )
    pipeline = make_pipeline(features, LogisticRegression(max_iter=2000))
    pipeline.fit(train_lines, train_labels)
    return list(pipeline.predict(lines))


def report(scores, confusions, name, n_lines, seconds) -> str:
    worst = sorted(
        ((label, s) for label, s in scores["per_class"].items() if s["support"]),
        key=lambda item: (item[1]["f1"], item[0]),
    )[:5]
    out = [
        f"Model:     {name}",
        f"Test set:  {n_lines} lines, {sum(1 for s in scores['per_class'].values() if s['support'])} classes",
        f"Accuracy:  {scores['accuracy']:.1%}",
        f"Macro F1:  {scores['macro_f1']:.3f}",
        f"Time:      {seconds:.1f}s",
        "",
        "Hardest classes (F1):",
        *(f"  {s['f1']:.2f}  {label}" for label, s in worst),
    ]
    if confusions:
        out += ["", "Most common mistakes (true -> predicted, count):"]
        out += [f"  {t} -> {p}  x{n}" for t, p, n in confusions]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a log classifier on the held-out test set")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--error-types", type=Path, default=Path("error_types.txt"))
    parser.add_argument("--model-dir", type=Path, default=Path("trained_model"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--baseline", action="store_true", help="evaluate the TF-IDF baseline instead")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN, help="training data for --baseline")
    parser.add_argument("--output", type=Path, help="also write the scores as JSON to this file")
    parser.add_argument(
        "--min-accuracy", type=float, default=0.0, help="exit with status 1 if accuracy is below this (0-1)"
    )
    args = parser.parse_args(argv)

    try:
        error_types = load_error_types(args.error_types)
        lines, labels = load_labelled(args.test_file, error_types)
        start = time.perf_counter()
        if args.baseline:
            name = "TF-IDF + logistic regression (baseline)"
            predicted = predict_baseline(args.train_file, error_types, lines)
        else:
            name = f"fine-tuned BERT ({args.model_dir})"
            predicted = predict_bert(args.model_dir, lines, args.batch_size)
        seconds = time.perf_counter() - start
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    scores = classification_scores(labels, predicted)
    confusions = top_confusions(labels, predicted)
    print(report(scores, confusions, name, len(lines), seconds))
    if args.output:
        payload = {
            "model": name,
            "test_lines": len(lines),
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
            "top_confusions": confusions,
            "per_class": scores["per_class"],
        }
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if scores["accuracy"] < args.min_accuracy:
        print(
            f"Accuracy {scores['accuracy']:.1%} is below --min-accuracy {args.min_accuracy:.1%}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
