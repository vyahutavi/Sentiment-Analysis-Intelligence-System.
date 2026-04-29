"""
Text Preprocessing Module.

Supports multi-format ingestion (CSV, JSON, Excel), spaCy-based cleaning
with batched nlp.pipe(), language filtering, and text statistics logging.
"""

import pandas as pd
import re
import os
import spacy
import logging

logger = logging.getLogger(__name__)

# Try to load the English language model, prompt user to download if missing
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.info("Downloading English language model for spaCy...")
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")


def _strip_noise(text: str) -> str:
    """
    Pre-spaCy regex pass: removes HTML tags, URLs, and non-standard symbols.
    """
    if not isinstance(text, str):
        return ""
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    
    # Remove excessive symbols or emojis (keep basic punctuation and words)
    text = re.sub(r'[^\w\s.,!?\'\"-]', '', text)
    
    return text


def clean_text(text: str) -> str:
    """
    Cleans raw text by removing HTML tags, URLs, excessive emojis/symbols,
    and then lemmatizes using spaCy.
    """
    stripped = _strip_noise(text)
    if not stripped.strip():
        return ""
    
    # Process with spaCy
    doc = nlp(stripped)
    
    # Lemmatize and remove extra whitespace
    tokens = [token.lemma_ for token in doc if not token.is_space]
    return " ".join(tokens)


def _load_dataframe(input_path: str) -> pd.DataFrame:
    """
    Load a DataFrame from CSV, JSON, or Excel based on file extension.
    """
    ext = os.path.splitext(input_path)[1].lower()
    
    if ext == ".csv":
        return pd.read_csv(input_path)
    elif ext == ".json":
        return pd.read_json(input_path)
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(input_path)
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported: .csv, .json, .xlsx, .xls"
        )


def _detect_language(texts: list, threshold: float = 0.2) -> list:
    """
    Simple language detection using spaCy's built-in capabilities.
    Returns a boolean mask — True for English (or undetermined), False for non-English.
    
    Uses a heuristic: ratio of English stop words.
    """
    mask = []
    for doc in nlp.pipe(texts, batch_size=256, disable=["ner", "parser"]):
        if len(doc) == 0:
            mask.append(True)
            continue
        stop_count = sum(1 for token in doc if token.is_stop)
        ratio = stop_count / max(len([t for t in doc if t.is_alpha]), 1)
        mask.append(ratio >= threshold)
    return mask


def preprocess_data(
    input_path: str,
    output_path: str,
    spacy_batch_size: int = 256,
    language_filter: bool = False,
    min_word_count: int = 2,
) -> pd.DataFrame:
    """
    Reads raw data (CSV/JSON/Excel), cleans it, and saves the processed version.
    Uses spaCy's nlp.pipe() for batched processing (5-10× faster on large datasets).

    Args:
        input_path: Path to raw input file.
        output_path: Where to save processed CSV.
        spacy_batch_size: Batch size for nlp.pipe().
        language_filter: If True, skip non-English rows.
        min_word_count: Drop reviews shorter than N words after cleaning.

    Returns:
        Processed DataFrame.
    """
    logger.info(f"Loading raw data from {input_path}...")
    df = _load_dataframe(input_path)
    initial_count = len(df)
    
    if 'text' not in df.columns or 'review_id' not in df.columns:
        raise ValueError("Input data must contain 'review_id' and 'text' columns.")
    
    logger.info(f"Loaded {initial_count} reviews.")
    
    # --- Language Filter ---
    if language_filter:
        logger.info("Applying language filter (keeping English-only)...")
        raw_texts = df['text'].fillna("").tolist()
        lang_mask = _detect_language(raw_texts)
        filtered_count = sum(1 for m in lang_mask if not m)
        df = df[lang_mask].reset_index(drop=True)
        if filtered_count > 0:
            logger.warning(f"Filtered out {filtered_count} non-English reviews.")
            
        if df.empty:
            logger.warning("All reviews were filtered out! Returning empty DataFrame.")
            df['cleaned_text'] = pd.Series(dtype=str)
            return df
    
    # --- Text Cleaning ---
    logger.info("Cleaning and lemmatizing text with spaCy (batched processing)...")
    
    # Step 1: Apply regex cleaning
    stripped_texts = [_strip_noise(t) for t in df['text'].tolist()]
    
    # Step 2: Batch-process with spaCy's nlp.pipe()
    cleaned = []
    for doc in nlp.pipe(stripped_texts, batch_size=spacy_batch_size):
        tokens = [token.lemma_ for token in doc if not token.is_space]
        cleaned.append(" ".join(tokens))
    
    df['cleaned_text'] = cleaned
    
    # --- Post-Cleaning Filters ---
    # Drop empty rows
    df = df[df['cleaned_text'].str.strip() != ""]
    
    # Drop rows below minimum word count
    if min_word_count > 1:
        df = df[df['cleaned_text'].apply(lambda x: len(x.split()) >= min_word_count)]
    
    dropped_count = initial_count - len(df)
    
    # --- Log Statistics ---
    word_counts = df['cleaned_text'].apply(lambda x: len(x.split()))
    logger.info("=" * 50)
    logger.info("TEXT STATISTICS")
    logger.info(f"  Input rows:      {initial_count}")
    logger.info(f"  Output rows:     {len(df)}")
    logger.info(f"  Dropped rows:    {dropped_count}")
    logger.info(f"  Avg word count:  {word_counts.mean():.1f}")
    logger.info(f"  Min word count:  {word_counts.min()}")
    logger.info(f"  Max word count:  {word_counts.max()}")
    logger.info("=" * 50)
    
    # Save processed data
    logger.info(f"Saving processed data to {output_path}...")
    df.to_csv(output_path, index=False)
    
    return df
