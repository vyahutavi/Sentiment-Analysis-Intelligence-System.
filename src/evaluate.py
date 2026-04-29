"""
Model Evaluation Module.

Generates evaluation metrics after training or for any labeled dataset:
- Confusion matrix
- Classification report (precision, recall, F1 per class)
- Per-class accuracy breakdown
- Saves report to text file
"""

import torch
import pandas as pd
import numpy as np
import logging
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABEL_NAMES = ["Negative", "Neutral", "Positive"]


def evaluate_model(
    data_path: str,
    model_path: str,
    output_path: str = "data/output/evaluation_report.txt",
    batch_size: int = 32,
    max_length: int = 128,
):
    """
    Evaluate a fine-tuned sentiment model on labeled data.

    Args:
        data_path: CSV with 'cleaned_text' and 'label' columns.
        model_path: Path to saved model directory.
        output_path: Where to save the evaluation report.
        batch_size: Inference batch size.
        max_length: Tokenizer max sequence length.

    Returns:
        Dict with evaluation metrics.
    """
    logger.info(f"Loading evaluation data from {data_path}...")
    df = pd.read_csv(data_path)

    if "cleaned_text" not in df.columns or "label" not in df.columns:
        raise ValueError("Evaluation data must contain 'cleaned_text' and 'label' columns.")

    texts = df["cleaned_text"].tolist()
    true_labels = df["label"].tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    logger.info(f"Loading model from {model_path}...")
    tokenizer = RobertaTokenizer.from_pretrained(model_path)
    model = RobertaForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()

    predicted_labels = []

    logger.info(f"Running evaluation on {len(texts)} samples...")
    for i in tqdm(range(0, len(texts), batch_size), desc="Evaluating"):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
        predicted_labels.extend(preds)

    # --- Compute Metrics ---
    cm = confusion_matrix(true_labels, predicted_labels, labels=[0, 1, 2])
    cls_report = classification_report(
        true_labels, predicted_labels, target_names=LABEL_NAMES, digits=4
    )
    overall_acc = accuracy_score(true_labels, predicted_labels)
    weighted_f1 = f1_score(true_labels, predicted_labels, average="weighted")

    # Per-class accuracy
    per_class_acc = {}
    for idx, name in LABEL_MAP.items():
        mask = [i for i, l in enumerate(true_labels) if l == idx]
        if mask:
            correct = sum(1 for i in mask if predicted_labels[i] == idx)
            per_class_acc[name] = round(correct / len(mask), 4)
        else:
            per_class_acc[name] = None

    # --- Build Report ---
    report_lines = [
        "=" * 60,
        "SENTIMENT MODEL EVALUATION REPORT",
        "=" * 60,
        "",
        f"Model:          {model_path}",
        f"Dataset:        {data_path}",
        f"Total Samples:  {len(texts)}",
        "",
        "-" * 60,
        "OVERALL METRICS",
        "-" * 60,
        f"Accuracy:       {overall_acc:.4f}",
        f"Weighted F1:    {weighted_f1:.4f}",
        "",
        "-" * 60,
        "PER-CLASS ACCURACY",
        "-" * 60,
    ]
    for name, acc in per_class_acc.items():
        acc_str = f"{acc:.4f}" if acc is not None else "N/A (no samples)"
        report_lines.append(f"  {name:12s}: {acc_str}")

    report_lines += [
        "",
        "-" * 60,
        "CONFUSION MATRIX",
        "-" * 60,
        f"{'':>12s}  {'Pred Neg':>10s}  {'Pred Neu':>10s}  {'Pred Pos':>10s}",
    ]
    for idx, name in enumerate(LABEL_NAMES):
        row = cm[idx]
        report_lines.append(f"  {name:>10s}  {row[0]:>10d}  {row[1]:>10d}  {row[2]:>10d}")

    report_lines += [
        "",
        "-" * 60,
        "CLASSIFICATION REPORT",
        "-" * 60,
        cls_report,
        "=" * 60,
    ]

    report_text = "\n".join(report_lines)

    # Print to terminal
    print(report_text)

    # Save to file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info(f"Evaluation report saved to {output_path}")

    return {
        "accuracy": overall_acc,
        "weighted_f1": weighted_f1,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate sentiment model")
    parser.add_argument("--data", type=str, required=True, help="Path to labeled CSV")
    parser.add_argument("--model", type=str, required=True, help="Path to model directory")
    parser.add_argument("--output", type=str, default="data/output/evaluation_report.txt")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    evaluate_model(args.data, args.model, args.output, args.batch_size)
