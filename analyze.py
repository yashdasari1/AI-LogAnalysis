# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
"""Classify ERROR/WARNING lines of a log file with the trained model."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from log_classifier import MODEL_DIR, load_model, predict
from log_utils import extract_error_details, read_log_lines, sanitize_for_display


def analyze_errors(file_path, model_dir=MODEL_DIR, batch_size=16):
    """Return ``[(log_line, predicted_error_type, confidence), ...]``."""
    model, tokenizer, error_types = load_model(model_dir)
    texts = list(read_log_lines(file_path))
    predictions = predict(model, tokenizer, error_types, texts, batch_size)
    return [(text, label, confidence) for text, (label, confidence) in zip(texts, predictions, strict=True)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Classify errors in a log file")
    parser.add_argument("log_file", type=Path, help="log file to analyze")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="after analysis, fine-tune the model on this log file (off by default)",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.log_file.is_file():
        print(f"Error: log file not found: {args.log_file}", file=sys.stderr)
        return 1

    try:
        analyzed = analyze_errors(args.log_file, args.model_dir, args.batch_size)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if not analyzed:
        print("No ERROR or WARNING lines found.")
        return 0

    for line, predicted_type, confidence in analyzed:
        print(f"Log Entry: {sanitize_for_display(line)}")
        print(f"Predicted Error Type: {predicted_type} (confidence {confidence:.1%})")
        details = extract_error_details(line)
        if details:
            print(f"Timestamp: {details['timestamp']}")
            print(f"Severity: {details['severity']}")
            print(f"Component: {sanitize_for_display(details['component'])}")
            print(f"Exception: {details['exception']}")
        print("---")

    counts = Counter(predicted_type for _, predicted_type, _ in analyzed)
    print(f"Summary: {len(analyzed)} lines, {len(counts)} error types")
    for predicted_type, count in counts.most_common():
        print(f"  {count:4d}  {predicted_type}")

    if args.retrain:
        # Imported lazily so plain analysis does not need the training module.
        from train import retrain

        print("Starting retraining...")
        try:
            retrain(args.model_dir, args.log_file)
        except (FileNotFoundError, ValueError) as error:
            print(f"Error during retraining: {error}", file=sys.stderr)
            return 1
        print("Retraining completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
