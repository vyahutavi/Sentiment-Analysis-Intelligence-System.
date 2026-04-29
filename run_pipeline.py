"""
Pipeline Orchestrator — One-click execution of the full sentiment analysis workflow.

Supports:
- YAML config loading with CLI overrides
- Per-step timing
- HTML dashboard report generation
- CSV and JSON output formats
"""

import os
import sys
import time
import argparse
import logging
from src.preprocess import preprocess_data
from src.predict import predict_batch
from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.1f}s"


def main():
    parser = argparse.ArgumentParser(description="Run Sentiment Analysis Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--raw", type=str, default=None, help="Path to raw input data")
    parser.add_argument("--processed", type=str, default=None, help="Path to save processed data")
    parser.add_argument("--output", type=str, default=None, help="Path to save final predictions")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size for model inference")
    parser.add_argument("--model_path", type=str, default=None, help="Path to fine-tuned model")
    parser.add_argument("--min_confidence", type=float, default=None, help="Min confidence threshold")
    parser.add_argument("--output_format", type=str, default=None, choices=["csv", "json"], help="Output format")
    parser.add_argument("--report", action="store_true", help="Generate HTML dashboard report")
    parser.add_argument("--no-report", action="store_true", help="Skip HTML report generation")

    args = parser.parse_args()

    # --- Load Config (YAML defaults + CLI overrides) ---
    cli_overrides = {
        k: v for k, v in vars(args).items()
        if v is not None and k not in ("config", "report", "no_report")
    }
    cfg = load_config(config_path=args.config, cli_overrides=cli_overrides)

    raw_path = args.raw or cfg.paths.raw_data
    processed_path = args.processed or cfg.paths.processed_data
    output_path = args.output or cfg.paths.output
    report_path = cfg.paths.report
    batch_size = args.batch_size or cfg.inference.batch_size
    model_path = args.model_path or (cfg.inference.model if cfg.inference.model != "cardiffnlp/twitter-roberta-base-sentiment" else None)
    min_confidence = args.min_confidence if args.min_confidence is not None else cfg.inference.min_confidence
    mixed_gap = cfg.inference.mixed_sentiment_gap
    output_format = args.output_format or cfg.inference.output_format
    generate_report = (args.report or cfg.report.generate) and not args.no_report

    # Ensure output directories exist
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pipeline_start = time.time()
    step_times = {}

    try:
        # --- Step 1: Preprocessing ---
        logger.info("=" * 60)
        logger.info("STEP 1 / 3 — Data Ingestion & Cleaning")
        logger.info("=" * 60)
        t0 = time.time()
        preprocess_data(
            raw_path,
            processed_path,
            spacy_batch_size=cfg.preprocessing.batch_size,
            language_filter=cfg.preprocessing.language_filter,
            min_word_count=cfg.preprocessing.min_word_count,
        )
        step_times["preprocessing"] = time.time() - t0
        logger.info(f"⏱  Preprocessing completed in {_format_time(step_times['preprocessing'])}")

        # --- Step 2: Inference ---
        logger.info("")
        logger.info("=" * 60)
        logger.info("STEP 2 / 3 — Sentiment Scoring")
        logger.info("=" * 60)
        t0 = time.time()
        predict_batch(
            processed_path, raw_path, output_path,
            batch_size=batch_size,
            model_path=model_path,
            min_confidence=min_confidence,
            mixed_sentiment_gap=mixed_gap,
            output_format=output_format,
        )
        step_times["inference"] = time.time() - t0
        logger.info(f"⏱  Inference completed in {_format_time(step_times['inference'])}")

        # --- Step 3: Report Generation ---
        if generate_report:
            logger.info("")
            logger.info("=" * 60)
            logger.info("STEP 3 / 3 — HTML Dashboard Report")
            logger.info("=" * 60)
            t0 = time.time()
            from src.report import generate_report as gen_report
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            gen_report(
                results_path=output_path,
                output_path=report_path,
                title=cfg.report.title,
                top_n=cfg.report.top_n_reviews,
            )
            step_times["report"] = time.time() - t0
            logger.info(f"⏱  Report generated in {_format_time(step_times['report'])}")
        else:
            logger.info("\nSkipping report generation (use --report to enable).")

        # --- Summary ---
        total_time = time.time() - pipeline_start
        logger.info("")
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Preprocessing:  {_format_time(step_times.get('preprocessing', 0))}")
        logger.info(f"  Inference:      {_format_time(step_times.get('inference', 0))}")
        if 'report' in step_times:
            logger.info(f"  Report:         {_format_time(step_times['report'])}")
        logger.info(f"  ─────────────────────────")
        logger.info(f"  Total:          {_format_time(total_time)}")
        logger.info("")
        logger.info(f"  Results:    {output_path}")
        if generate_report:
            logger.info(f"  Dashboard:  {report_path}")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Data validation error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
