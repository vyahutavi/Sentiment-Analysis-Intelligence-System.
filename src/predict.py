"""
Sentiment Prediction Module.

Loads RoBERTa for batched inference with:
- Full probability distribution (all 3 classes)
- Mixed sentiment detection
- Confidence thresholding
- CSV and JSON output support
"""

import torch
import json
import pandas as pd
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

# Mapping specific to cardiffnlp/twitter-roberta-base-sentiment
# 0 -> Negative, 1 -> Neutral, 2 -> Positive
LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


def predict_batch(
    processed_data_path: str,
    raw_data_path: str,
    output_path: str,
    batch_size: int = 32,
    max_length: int = 128,
    model_path: str = None,
    min_confidence: float = 0.0,
    mixed_sentiment_gap: float = 0.10,
    output_format: str = "csv",
):
    """
    Loads RoBERTa, performs batched inference, computes softmax confidence,
    and saves the output in the requested reporting format.

    Args:
        processed_data_path: Path to processed CSV.
        raw_data_path: Path to raw CSV (for original review text).
        output_path: Where to save results.
        batch_size: Number of reviews per inference batch.
        max_length: Maximum token length for tokenizer.
        model_path: Path to a fine-tuned model directory. If None, uses the
                    pre-trained cardiffnlp model.
        min_confidence: Minimum confidence threshold. Predictions below this
                        are labeled as 'Uncertain'.
        mixed_sentiment_gap: If the gap between top-2 class probabilities is
                             less than this value, the review is flagged as mixed.
        output_format: Output format — 'csv' or 'json'.
    """
    logger.info("Loading data...")
    df_raw = pd.read_csv(raw_data_path)
    df_processed = pd.read_csv(processed_data_path)

    # Rename columns explicitly before merge to avoid fragile text_x / text_y suffixes
    df_raw = df_raw.rename(columns={'text': 'original_review'})
    df_processed = df_processed.rename(columns={'text': 'raw_text'})

    df = pd.merge(df_raw, df_processed, on='review_id', how='inner')

    texts = df['cleaned_text'].tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Use fine-tuned model if provided, otherwise use pre-trained cardiffnlp model
    model_name = model_path if model_path else "cardiffnlp/twitter-roberta-base-sentiment"

    logger.info(f"Loading model: {model_name}...")
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    model = RobertaForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    sentiments = []
    confidences = []
    probs_neg = []
    probs_neu = []
    probs_pos = []
    mixed_flags = []

    logger.info(f"Running inference on {len(texts)} samples (Batch Size: {batch_size})...")
    if min_confidence > 0:
        logger.info(f"Confidence threshold: {min_confidence} (below → 'Uncertain')")

    for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
        batch_texts = texts[i:i + batch_size]

        # Tokenize batch
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        # Softmax layer to convert model outputs into probability distribution
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

        # Get the highest probability and its class index
        batch_confidences, predicted_classes = torch.max(probs, dim=-1)

        for j in range(len(batch_texts)):
            class_idx = predicted_classes[j].item()
            conf = batch_confidences[j].item()

            p_neg = round(probs[j][0].item(), 4)
            p_neu = round(probs[j][1].item(), 4)
            p_pos = round(probs[j][2].item(), 4)

            label = LABEL_MAP.get(class_idx, "Unknown")
            if min_confidence > 0 and conf < min_confidence:
                label = "Uncertain"

            # Mixed sentiment: top-2 classes within gap threshold
            sorted_probs = sorted([p_neg, p_neu, p_pos], reverse=True)
            is_mixed = (sorted_probs[0] - sorted_probs[1]) < mixed_sentiment_gap

            sentiments.append(label)
            confidences.append(round(conf, 4))
            probs_neg.append(p_neg)
            probs_neu.append(p_neu)
            probs_pos.append(p_pos)
            mixed_flags.append(is_mixed)

    # Format for final report
    results_df = pd.DataFrame({
        "review_id": df["review_id"],
        "original_review": df["original_review"],
        "sentiment": sentiments,
        "confidence_score": confidences,
        "prob_negative": probs_neg,
        "prob_neutral": probs_neu,
        "prob_positive": probs_pos,
        "is_mixed": mixed_flags,
    })

    # --- Save in requested format ---
    if output_format == "json":
        json_path = output_path.rsplit(".", 1)[0] + ".json"
        results_df.to_json(json_path, orient="records", indent=2)
        logger.info(f"Saving JSON report to {json_path}...")
    else:
        results_df.to_csv(output_path, index=False)
        logger.info(f"Saving CSV report to {output_path}...")

    # --- Log Summary ---
    mixed_count = sum(mixed_flags)
    uncertain_count = sentiments.count("Uncertain")
    logger.info("=" * 50)
    logger.info("INFERENCE SUMMARY")
    logger.info(f"  Total:     {len(sentiments)}")
    logger.info(f"  Positive:  {sentiments.count('Positive')}")
    logger.info(f"  Neutral:   {sentiments.count('Neutral')}")
    logger.info(f"  Negative:  {sentiments.count('Negative')}")
    if uncertain_count:
        logger.info(f"  Uncertain: {uncertain_count}")
    if mixed_count:
        logger.info(f"  Mixed:     {mixed_count}")
    logger.info(f"  Avg Conf:  {sum(confidences)/len(confidences):.4f}")
    logger.info("=" * 50)
    logger.info("Done!")

    return results_df


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=str, default="../data/processed/processed_reviews.csv")
    parser.add_argument("--raw", type=str, default="../data/raw/reviews.csv")
    parser.add_argument("--output", type=str, default="../data/output/results.csv")
    parser.add_argument("--model_path", type=str, default=None, help="Path to fine-tuned model")
    parser.add_argument("--min_confidence", type=float, default=0.0, help="Min confidence threshold")
    parser.add_argument("--output_format", type=str, default="csv", choices=["csv", "json"])
    args = parser.parse_args()

    predict_batch(
        args.processed, args.raw, args.output,
        model_path=args.model_path,
        min_confidence=args.min_confidence,
        output_format=args.output_format,
    )
