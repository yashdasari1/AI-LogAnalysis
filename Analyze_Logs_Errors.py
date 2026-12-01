# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
"""Classify ERROR/WARNING lines of a log file with the trained model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from log_classifier import MODEL_DIR, ErrorDataset, get_device, load_model
from log_utils import extract_error_details, read_log_lines, sanitize_for_display


def analyze_errors(file_path, model_dir=MODEL_DIR, batch_size=16):
    """Return ``[(log_line, predicted_error_type, confidence), ...]``."""
    model, tokenizer, error_types = load_model(model_dir)
    texts = list(read_log_lines(file_path))
    if not texts:
        return []

    dataloader = DataLoader(ErrorDataset(texts, tokenizer), batch_size=batch_size)
    device = get_device()
    model.to(device)
    model.eval()

    results = []
    index = 0
    with torch.no_grad():
        for batch in dataloader:
            outputs = model(
                batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            probabilities = torch.softmax(outputs.logits, dim=1)
            confidences, predictions = probabilities.max(dim=1)
            for confidence, prediction in zip(confidences.tolist(), predictions.tolist(), strict=False):
                results.append((texts[index], error_types[prediction], confidence))
                index += 1
    return results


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

    if args.retrain:
        # Imported lazily so plain analysis does not need the training module.
        from Error_Classifier_Initial_Training import retrain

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
