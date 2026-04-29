# Sentiment Analysis Pipeline

A production-grade AI workflow that reads customer reviews, cleans them with **spaCy**, and outputs highly reliable sentiment scores using **RoBERTa** — with an interactive HTML dashboard, REST API, YAML config, and multi-format I/O.

## Project Structure

```text
sentiment-analysis-pipeline/
├── config.yaml                 # Central YAML configuration
├── data/
│   ├── raw/                    # Original CSV/JSON/Excel files
│   ├── processed/              # Tokenized/cleaned data
│   └── output/                 # Final predictions + HTML dashboard
├── models/
│   └── sentiment_roberta/      # Saved model weights and config
├── notebooks/
│   └── exploration.ipynb       # Interactive walkthrough
├── src/
│   ├── __init__.py
│   ├── config.py               # YAML config loader with dataclass types
│   ├── preprocess.py           # spaCy cleaning (CSV/JSON/Excel input)
│   ├── predict.py              # Batched inference with full probabilities
│   ├── train.py                # Fine-tuning with auto-evaluation
│   ├── evaluate.py             # Confusion matrix + classification report
│   ├── report.py               # HTML dashboard generator (Chart.js)
│   └── api.py                  # FastAPI REST endpoint
├── tests/
│   ├── test_preprocess.py      # Preprocessing unit tests
│   ├── test_predict.py         # Prediction unit tests
│   └── test_config.py          # Config loading unit tests
├── requirements.txt            # Dependencies
├── README.md                   # This file
└── run_pipeline.py             # One-click pipeline with timing
```

## Setup & Installation

1. Install all dependencies:
```bash
pip install -r requirements.txt
```
2. Download the spaCy language model:
```bash
python -m spacy download en_core_web_sm
```

## Quick Start — Full Pipeline

Place your data into `data/raw/reviews.csv` (columns: `review_id`, `text`), then run:

```bash
python run_pipeline.py
```

This executes all 3 steps automatically:
1. **Preprocessing** — Clean text with spaCy
2. **Inference** — Score with RoBERTa
3. **Dashboard** — Generate HTML report

### With Custom Options

```bash
python run_pipeline.py \
    --config config.yaml \
    --raw data/raw/reviews.csv \
    --batch_size 64 \
    --min_confidence 0.6 \
    --output_format json \
    --report
```

### Pipeline Output

| File | Description |
|---|---|
| `data/output/results.csv` | Predictions with confidence + probabilities |
| `data/output/dashboard.html` | Interactive HTML dashboard with charts |

### Output Columns

| Column | Description |
|---|---|
| `review_id` | Original review identifier |
| `original_review` | Raw review text |
| `sentiment` | Positive, Neutral, Negative, or Uncertain |
| `confidence_score` | Softmax probability of predicted class |
| `prob_negative` | P(Negative) |
| `prob_neutral` | P(Neutral) |
| `prob_positive` | P(Positive) |
| `is_mixed` | True if top-2 classes are within 10% gap |

## Configuration

All settings are in `config.yaml`. CLI flags override YAML values:

```yaml
inference:
  model: "cardiffnlp/twitter-roberta-base-sentiment"
  batch_size: 32
  min_confidence: 0.6      # Below → "Uncertain"
  mixed_sentiment_gap: 0.10
  output_format: "csv"     # or "json"

preprocessing:
  language_filter: true
  min_word_count: 2
```

## Multi-Format Input

The pipeline accepts **CSV**, **JSON**, and **Excel** files:

```bash
python run_pipeline.py --raw data/raw/reviews.json
python run_pipeline.py --raw data/raw/reviews.xlsx
```

## REST API

Start the API server for real-time predictions:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### Endpoints

**Health Check:**
```bash
curl http://localhost:8000/health
```

**Single Prediction:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing!"}'
```

**Batch Prediction:**
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great product!", "Terrible service.", "It is okay."]}'
```

### API Response Format

```json
{
  "text": "This product is amazing!",
  "sentiment": "Positive",
  "confidence": 0.9812,
  "prob_negative": 0.0051,
  "prob_neutral": 0.0137,
  "prob_positive": 0.9812,
  "is_mixed": false
}
```

## Fine-Tuning

Fine-tune RoBERTa on your own labeled data (requires a `label` column: 0=Negative, 1=Neutral, 2=Positive):

```bash
python src/train.py --data_path data/processed/labeled_reviews.csv --epochs 5
```

The training module:
- Performs 80/20 stratified split
- Tracks weighted F1 and accuracy per epoch
- Saves best model by F1 score
- Saves training metrics to `models/sentiment_roberta/training_metrics.json`
- Auto-runs evaluation after training

## Model Evaluation

Evaluate a fine-tuned model on labeled data:

```bash
python src/evaluate.py --data data/processed/labeled.csv --model models/sentiment_roberta
```

Outputs a full classification report with confusion matrix to `data/output/evaluation_report.txt`.

## Running Tests

```bash
python -m pytest tests/ -v
```

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Deep learning backend |
| `transformers` | HuggingFace RoBERTa models |
| `spacy` | Text cleaning & lemmatization |
| `pandas` | Data handling |
| `scikit-learn` | Metrics & train/test split |
| `pyyaml` | Configuration loading |
| `fastapi` + `uvicorn` | REST API endpoint |
| `openpyxl` | Excel file support |
| `pytest` | Unit testing |
| `tqdm` | Progress bars |
