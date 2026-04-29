"""
Real Data Downloader — Fetches Amazon product reviews from HuggingFace Datasets.

Downloads English Amazon reviews and formats them for the sentiment pipeline:
- Output columns: review_id, text
- Saves to data/raw/reviews.csv (replacing demo data)
- Also saves a labeled version for fine-tuning (review_id, text, label)

Dataset: mteb/amazon_reviews_multi (English split)
  - Stars 1-2 → label 0 (Negative)
  - Star 3    → label 1 (Neutral)
  - Stars 4-5 → label 2 (Positive)

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --samples 1000
    python scripts/download_data.py --samples 500 --include-labels
"""

import os
import sys
import argparse
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Project root (one level up from scripts/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def star_to_label(star: int) -> int:
    """Convert 1-5 star rating to 3-class sentiment label."""
    if star <= 2:
        return 0  # Negative
    elif star == 3:
        return 1  # Neutral
    else:
        return 2  # Positive


def download_amazon_reviews(num_samples: int = 500, include_labels: bool = False):
    """
    Download real Amazon product reviews from HuggingFace.

    Args:
        num_samples: Number of reviews to download (max ~200k available).
        include_labels: If True, also save a labeled CSV for fine-tuning.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error(
            "The 'datasets' package is required. Install it with:\n"
            "  pip install datasets"
        )
        sys.exit(1)

    logger.info(f"Downloading {num_samples} Amazon reviews from HuggingFace...")
    logger.info("(This may take a minute on first run — the dataset will be cached.)")

    # Load English Amazon reviews
    dataset = load_dataset(
        "mteb/amazon_reviews_multi",
        "en",
        split=f"train[:{num_samples}]",
        trust_remote_code=True,
    )

    logger.info(f"Downloaded {len(dataset)} reviews.")

    # Build DataFrame
    reviews = []
    for i, row in enumerate(dataset):
        reviews.append({
            "review_id": i + 1,
            "text": row["text"].strip(),
            "stars": row["label"],  # 0-4 in the dataset (mapped from 1-5 stars)
        })

    df = pd.DataFrame(reviews)

    # The dataset uses 0-indexed labels (0=1star, 4=5stars), convert to 1-5
    df["stars"] = df["stars"] + 1

    # Drop empty or very short reviews
    df = df[df["text"].str.len() > 10].reset_index(drop=True)
    df["review_id"] = range(1, len(df) + 1)

    # --- Save raw data (for pipeline) ---
    raw_dir = os.path.join(PROJECT_ROOT, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    raw_path = os.path.join(raw_dir, "reviews.csv")
    df[["review_id", "text"]].to_csv(raw_path, index=False)
    logger.info(f"✅ Saved {len(df)} reviews to {raw_path}")

    # --- Save labeled data (for fine-tuning) ---
    if include_labels:
        df["label"] = df["stars"].apply(star_to_label)

        labeled_path = os.path.join(raw_dir, "labeled_reviews.csv")
        df[["review_id", "text", "label"]].to_csv(labeled_path, index=False)
        logger.info(f"✅ Saved labeled data to {labeled_path}")

        # Print label distribution
        dist = df["label"].value_counts().sort_index()
        logger.info("Label distribution:")
        logger.info(f"  Negative (0): {dist.get(0, 0)}")
        logger.info(f"  Neutral  (1): {dist.get(1, 0)}")
        logger.info(f"  Positive (2): {dist.get(2, 0)}")

    # --- Print stats ---
    logger.info("")
    logger.info("=" * 50)
    logger.info("DATASET STATISTICS")
    logger.info("=" * 50)
    logger.info(f"  Total reviews:     {len(df)}")
    logger.info(f"  Avg text length:   {df['text'].str.len().mean():.0f} chars")
    logger.info(f"  Min text length:   {df['text'].str.len().min()} chars")
    logger.info(f"  Max text length:   {df['text'].str.len().max()} chars")
    logger.info(f"  Star distribution:")
    for star in sorted(df["stars"].unique()):
        count = (df["stars"] == star).sum()
        logger.info(f"    ⭐ {star}: {count} reviews ({count/len(df)*100:.1f}%)")
    logger.info("=" * 50)

    # --- Show sample reviews ---
    logger.info("")
    logger.info("Sample reviews:")
    for _, row in df.head(3).iterrows():
        snippet = row["text"][:100] + ("..." if len(row["text"]) > 100 else "")
        logger.info(f"  [{row['stars']}⭐] {snippet}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download real Amazon reviews")
    parser.add_argument(
        "--samples", type=int, default=500,
        help="Number of reviews to download (default: 500)"
    )
    parser.add_argument(
        "--include-labels", action="store_true",
        help="Also save a labeled CSV for fine-tuning"
    )
    args = parser.parse_args()

    download_amazon_reviews(
        num_samples=args.samples,
        include_labels=args.include_labels,
    )
