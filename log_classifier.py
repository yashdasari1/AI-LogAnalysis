# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
"""Shared torch/transformers code: dataset, model I/O and the training loop."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertForSequenceClassification, BertTokenizer

from log_utils import extract_error_type, load_error_types, read_log_lines

MODEL_DIR = Path("trained_model")
ERROR_TYPES_FILE = Path("error_types.txt")
MAX_LENGTH = 256
ERROR_TYPES_COPY = "error_types.txt"  # copy stored inside the model directory


class ErrorDataset(Dataset):
    """Tokenised log lines, optionally with integer labels."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer,
        labels: Sequence[int] | None = None,
        max_length: int = MAX_LENGTH,
    ):
        if labels is not None and len(labels) != len(texts):
            raise ValueError("texts and labels must have the same length")
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        item = {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def build_labeled_dataset(log_file, error_types: Sequence[str], tokenizer) -> ErrorDataset:
    """Build a labelled dataset from a log file.

    Lines whose error type is not in ``error_types`` are skipped with a warning
    summary, because the classifier head has a fixed number of outputs.
    """
    type_to_id = {name: i for i, name in enumerate(error_types)}
    texts: list[str] = []
    labels: list[int] = []
    unknown: Counter = Counter()
    for line in read_log_lines(log_file):
        error_type = extract_error_type(line)
        if error_type is None:
            continue
        if error_type in type_to_id:
            texts.append(line)
            labels.append(type_to_id[error_type])
        else:
            unknown[error_type] += 1
    if unknown:
        listed = ", ".join(f"{name} x{count}" for name, count in sorted(unknown.items()))
        print(
            f"Warning: skipped lines with error types missing from the label list: {listed}. "
            "Add them to error_types.txt and retrain from scratch to learn them."
        )
    return ErrorDataset(texts, tokenizer, labels)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit(
    model,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 3,
    lr: float = 2e-5,
    val_loader: DataLoader | None = None,
) -> None:
    """Fine-tune ``model`` in place; print per-epoch losses."""
    if len(train_loader) == 0:
        raise ValueError("No training examples: the log file has no usable ERROR/WARNING lines.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += outputs.loss.item()
        message = f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss / len(train_loader):.4f}"

        if val_loader is not None and len(val_loader) > 0:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    outputs = model(
                        batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        labels=batch["labels"].to(device),
                    )
                    val_loss += outputs.loss.item()
            message += f", Val Loss: {val_loss / len(val_loader):.4f}"
        print(message)


def save_model(model, tokenizer, error_types: Sequence[str], target_dir: Path | str) -> None:
    """Save model, tokenizer and label list to ``target_dir`` without losing the old copy.

    Writes to a temporary sibling directory first, so a crash mid-save cannot
    destroy an existing model. Weights are stored as safetensors (no pickle).
    """
    target = Path(target_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.config.id2label = dict(enumerate(error_types))
    model.config.label2id = {name: i for i, name in enumerate(error_types)}

    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}_tmp_", dir=target.parent))
    backup = target.with_name(f".{target.name}_old")
    try:
        model.save_pretrained(tmp, safe_serialization=True)
        tokenizer.save_pretrained(tmp)
        (tmp / ERROR_TYPES_COPY).write_text("\n".join(error_types) + "\n", encoding="utf-8")
        if backup.exists():
            shutil.rmtree(backup)
        if target.exists():
            os.replace(target, backup)
        os.replace(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def load_model(model_dir: Path | str):
    """Load ``(model, tokenizer, error_types)`` from a directory made by ``save_model``."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory '{model_dir}' not found. Run: python Error_Classifier_Initial_Training.py"
        )
    model = BertForSequenceClassification.from_pretrained(model_dir, use_safetensors=True)  # nosec B615 - local directory
    tokenizer = BertTokenizer.from_pretrained(model_dir)  # nosec B615 - local directory
    labels_copy = model_dir / ERROR_TYPES_COPY
    if labels_copy.is_file():
        error_types = load_error_types(labels_copy)
    else:
        error_types = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if len(error_types) != model.config.num_labels:
        raise ValueError(
            f"Label list has {len(error_types)} entries but the model has {model.config.num_labels} outputs."
        )
    return model, tokenizer, error_types
