"""
Model Fine-Tuning Module.

Fine-tunes RoBERTa-base on labeled sentiment data with:
- 80/20 stratified train/validation split
- Proportional warmup steps
- F1-optimized best model selection
- Training metrics saved to JSON
- Auto-evaluation after training
"""

import torch
import json
import pandas as pd
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import Dataset
import numpy as np
import os
import logging

logger = logging.getLogger(__name__)


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(pred):
    """
    Computes accuracy and F1-score for validation tracking.
    """
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    f1 = f1_score(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1
    }


def train_model(
    data_path: str,
    output_dir: str = "models/sentiment_roberta",
    base_model: str = "roberta-base",
    num_labels: int = 3,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    test_split: float = 0.2,
    warmup_ratio: float = 0.1,
    metric: str = "f1",
    seed: int = 42,
    auto_evaluate: bool = True,
):
    """
    Fine-tunes RoBERTa-base on the processed data.

    Args:
        data_path: Path to processed CSV with 'cleaned_text' and 'label' columns.
        output_dir: Where to save the fine-tuned model.
        base_model: HuggingFace base model name.
        num_labels: Number of classification labels.
        epochs: Training epochs.
        batch_size: Per-device batch size.
        learning_rate: Learning rate.
        weight_decay: Weight decay for AdamW.
        test_split: Fraction for validation split.
        warmup_ratio: Warmup as fraction of total training steps.
        metric: Metric for best model selection.
        seed: Random seed for reproducibility.
        auto_evaluate: Run evaluation after training finishes.
    """
    logger.info(f"Loading processed data from {data_path}...")
    df = pd.read_csv(data_path)

    # Ensure labels exist
    if 'label' not in df.columns:
        raise ValueError(
            "'label' column not found in data. Training requires labeled data.\n"
            "Expected column 'label' with integer values: 0=Negative, 1=Neutral, 2=Positive.\n"
            "Please add a 'label' column to your processed CSV before fine-tuning."
        )

    texts = df['cleaned_text'].tolist()
    labels = df['label'].tolist()

    # Stratified split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=test_split, random_state=seed, stratify=labels
    )
    logger.info(f"Train: {len(train_texts)} samples | Val: {len(val_texts)} samples")

    logger.info(f"Loading {base_model} tokenizer and model...")
    tokenizer = RobertaTokenizer.from_pretrained(base_model)
    model = RobertaForSequenceClassification.from_pretrained(base_model, num_labels=num_labels)

    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)

    # Calculate warmup steps proportional to dataset size
    total_train_steps = (len(train_texts) // batch_size + 1) * epochs
    warmup_steps = max(1, int(total_train_steps * warmup_ratio))
    logger.info(f"Total steps: {total_train_steps} | Warmup steps: {warmup_steps}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir='./logs',
        load_best_model_at_end=True,
        metric_for_best_model=metric,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    logger.info("Starting training...")
    train_result = trainer.train()

    # Save model + tokenizer
    logger.info(f"Saving final model to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training metrics to JSON
    metrics = {
        "train_runtime": train_result.metrics.get("train_runtime"),
        "train_loss": train_result.metrics.get("train_loss"),
        "epochs": epochs,
        "train_samples": len(train_texts),
        "val_samples": len(val_texts),
    }

    # Get final eval metrics
    eval_result = trainer.evaluate()
    metrics["eval_accuracy"] = eval_result.get("eval_accuracy")
    metrics["eval_f1"] = eval_result.get("eval_f1")
    metrics["eval_loss"] = eval_result.get("eval_loss")

    metrics_path = os.path.join(output_dir, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Training metrics saved to {metrics_path}")

    logger.info("=" * 50)
    logger.info("TRAINING COMPLETE")
    logger.info(f"  Final Eval Accuracy: {metrics.get('eval_accuracy', 'N/A')}")
    logger.info(f"  Final Eval F1:       {metrics.get('eval_f1', 'N/A')}")
    logger.info(f"  Train Loss:          {metrics.get('train_loss', 'N/A')}")
    logger.info("=" * 50)

    # Auto-evaluate on validation set
    if auto_evaluate:
        try:
            from src.evaluate import evaluate_model
            eval_data_path = os.path.join(os.path.dirname(data_path), "eval_split.csv")
            eval_df = pd.DataFrame({"cleaned_text": val_texts, "label": val_labels})
            eval_df.to_csv(eval_data_path, index=False)
            evaluate_model(
                data_path=eval_data_path,
                model_path=output_dir,
                output_path=os.path.join(os.path.dirname(output_dir), "evaluation_report.txt"),
            )
        except Exception as e:
            logger.warning(f"Auto-evaluation failed: {e}")

    logger.info("Training complete!")
    return metrics


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/processed/processed_reviews.csv")
    parser.add_argument("--output_dir", type=str, default="models/sentiment_roberta")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    train_model(
        args.data_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
