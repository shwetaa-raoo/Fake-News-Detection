"""
train.py — Fine-tune DistilBERT on the LIAR dataset for fake news detection.
Run this ONCE to generate your saved model, then load it in app.py.

Usage:
    python train.py

Output:
    ./model/  — saved model directory (load with from_pretrained('./model'))
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
import os

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "distilbert-base-uncased"
MAX_LEN      = 256
BATCH_SIZE   = 16
EPOCHS       = 4
LR           = 2e-5
SAVE_PATH    = "./model"
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")


# ── Dataset ───────────────────────────────────────────────────────────────────
class FakeNewsDataset(Dataset):
    """
    Expects a DataFrame with columns: 'text' and 'label' (0=fake, 1=real).

    LIAR Dataset: https://huggingface.co/datasets/liar
    Install:  pip install datasets
    """
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_liar_dataset():
    """
    Download and prepare the LIAR dataset.
    Labels: pants-fire, false, barely-true → 0 (fake)
            half-true, mostly-true, true    → 1 (real)
    """
    try:
        from datasets import load_dataset
        dataset = load_dataset("liar")

        label_map = {
            "pants-fire":  0,
            "false":       0,
            "barely-true": 0,
            "half-true":   1,
            "mostly-true": 1,
            "true":        1,
        }

        def process(split):
            texts  = [row["statement"] for row in dataset[split]]
            labels = [label_map.get(row["label"], -1) for row in dataset[split]]
            # Filter invalid labels
            valid  = [(t, l) for t, l in zip(texts, labels) if l != -1]
            return [v[0] for v in valid], [v[1] for v in valid]

        train_texts, train_labels = process("train")
        test_texts,  test_labels  = process("test")
        val_texts,   val_labels   = process("validation")

        print(f"Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")
        return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels

    except ImportError:
        print("datasets library not found. Install: pip install datasets")
        raise


# ── Training Loop ─────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss, preds_all, labels_all = 0, [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["label"].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss    = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
        preds_all.extend(preds)
        labels_all.extend(labels.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    f1  = f1_score(labels_all, preds_all, average="weighted")
    return total_loss / len(loader), acc, f1


def evaluate(model, loader):
    model.eval()
    total_loss, preds_all, labels_all = 0, [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["label"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            preds_all.extend(preds)
            labels_all.extend(labels.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    f1  = f1_score(labels_all, preds_all, average="weighted")
    return total_loss / len(loader), acc, f1, preds_all, labels_all


def main():
    print("Loading dataset...")
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = load_liar_dataset()

    print("Loading tokenizer & model...")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    model     = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(DEVICE)

    train_ds = FakeNewsDataset(train_texts, train_labels, tokenizer, MAX_LEN)
    val_ds   = FakeNewsDataset(val_texts,   val_labels,   tokenizer, MAX_LEN)
    test_ds  = FakeNewsDataset(test_texts,  test_labels,  tokenizer, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    best_val_f1 = 0
    print("\n Starting training...\n" + "─" * 60)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, optimizer, scheduler)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader)

        print(f"Epoch {epoch}/{EPOCHS}")
        print(f"  Train → Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
        print(f"  Val   → Loss: {val_loss:.4f}   | Acc: {val_acc:.4f}   | F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(SAVE_PATH)
            tokenizer.save_pretrained(SAVE_PATH)
            print(f"  ✅ Best model saved to {SAVE_PATH}")
        print()

    # Final test evaluation
    print("─" * 60)
    print("Loading best model for final evaluation...")
    model = DistilBertForSequenceClassification.from_pretrained(SAVE_PATH).to(DEVICE)
    _, test_acc, test_f1, preds, labels = evaluate(model, test_loader)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print(f"Test F1 Score: {test_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=["FAKE", "REAL"]))


if __name__ == "__main__":
    main()
