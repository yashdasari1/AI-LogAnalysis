# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
"""Train or retrain the BERT error-log classifier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import random_split
from transformers import BertForSequenceClassification, BertTokenizer

from log_classifier import (
    ERROR_TYPES_FILE,
    MODEL_DIR,
    build_labeled_dataset,
    fit,
    get_device,
    load_model,
    make_loader,
    save_model,
    set_seed,
)
from log_utils import load_error_types

DEFAULT_TRAIN_LOG = Path("data/train.txt")
# Pinned commit of google-bert/bert-base-uncased: reproducible and safe from upstream changes.
BASE_MODEL = "google-bert/bert-base-uncased"
BASE_MODEL_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


def train_initial(model, tokenizer, log_file, error_types, model_dir, epochs=8, batch_size=16, lr=5e-5):
    """Fine-tune ``model`` on ``log_file`` and save it to ``model_dir``."""
    dataset = build_labeled_dataset(log_file, error_types, tokenizer)
    if len(dataset) < 2:
        raise ValueError(f"Need at least 2 labelled log lines in {log_file}, found {len(dataset)}.")

    val_size = max(1, int(0.2 * len(dataset)))
    generator = torch.Generator().manual_seed(42)
    train_set, val_set = random_split(dataset, [len(dataset) - val_size, val_size], generator=generator)

    train_loader = make_loader(train_set, batch_size, shuffle=True)
    val_loader = make_loader(val_set, batch_size)

    device = get_device()
    model.to(device)
    fit(model, train_loader, device, epochs=epochs, lr=lr, val_loader=val_loader)
    save_model(model, tokenizer, error_types, model_dir)
    print(f"Model trained and saved to {model_dir}. Number of error types: {len(error_types)}")


def retrain(model_dir, log_file, epochs=3, batch_size=16, lr=2e-5):
    """Continue training the saved model on ``log_file`` and overwrite it safely."""
    if not Path(log_file).is_file():
        raise FileNotFoundError(f"No log file found for retraining at {log_file}")
    model, tokenizer, error_types = load_model(model_dir)
    dataset = build_labeled_dataset(log_file, error_types, tokenizer)
    if len(dataset) == 0:
        raise ValueError(f"No labelled log lines for known error types in {log_file}.")

    print(f"Retraining model with log file: {log_file}")
    loader = make_loader(dataset, batch_size, shuffle=True)
    device = get_device()
    model.to(device)
    fit(model, loader, device, epochs=epochs, lr=lr)
    save_model(model, tokenizer, error_types, model_dir)
    print(f"Retrained model saved to {model_dir}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train or retrain the error classifier")
    parser.add_argument(
        "--mode",
        choices=["train", "retrain"],
        default="train",
        help="train: initial training from the base BERT model; "
        "retrain: continue training the saved model (default: %(default)s)",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help=f"log file: training data (default: {DEFAULT_TRAIN_LOG}); required for --mode retrain",
    )
    parser.add_argument("--error-types", type=Path, default=ERROR_TYPES_FILE)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("--epochs and --batch-size must be >= 1 and --lr must be > 0")
    if args.mode == "retrain" and args.log_file is None:
        parser.error("--mode retrain requires --log-file")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    try:
        if args.mode == "train":
            log_file = args.log_file or DEFAULT_TRAIN_LOG
            error_types = load_error_types(args.error_types)
            print("Starting initial training...")
            tokenizer = BertTokenizer.from_pretrained(BASE_MODEL, revision=BASE_MODEL_REVISION)
            model = BertForSequenceClassification.from_pretrained(
                BASE_MODEL,
                revision=BASE_MODEL_REVISION,
                num_labels=len(error_types),
                use_safetensors=True,
            )
            train_initial(
                model,
                tokenizer,
                log_file,
                error_types,
                args.model_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            )
        else:
            retrain(
                args.model_dir,
                args.log_file,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            )
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
